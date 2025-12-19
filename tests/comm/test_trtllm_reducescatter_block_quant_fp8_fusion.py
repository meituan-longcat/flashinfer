#!/usr/bin/env python3
"""
Debug script for reduce-scatter fusion test.
"""
import multiprocessing as mp
import socket
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

import flashinfer.comm as comm
from flashinfer.testing.utils import dequantize_fp8
from sgl_kernel import sgl_per_token_group_quant_fp8

# Usage: test var
MAX_TOKEN_NUM = 2048


def _run_debug_worker(world_size, rank, dtype, hidden_dim, distributed_init_port):
    """Simplified worker function with detailed error reporting."""
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    distributed_init_method = f"tcp://localhost:{distributed_init_port}"
    dist.init_process_group(
        backend="nccl",
        init_method=distributed_init_method,
        rank=rank,
        world_size=world_size,
        device_id=torch.device(f"cuda:{rank}"),
    )
    group = dist.group.WORLD

    try:

        # Test parameters
        token_nums = [4, 15, 16, 33, 128, 256, 1024, 2048]
        pattern_codes = [
            comm.ReduceScatterFusionPattern.kRSResidualRMSNormFP8BlockWiseQuant,
        ]
        launch_with_pdls = [True, False]
        use_oneshots = [True]
        trigger_completion_at_ends = [True, False]
        fp32_accs = [True, False]
        lamport_use_fp32 = dtype == torch.float32

        ipc_handles, workspace_tensor, workspace_metadata = (
            comm.trtllm_create_ipc_workspace_for_reduce_scatter_fusion(
                rank,
                world_size,
                MAX_TOKEN_NUM,
                hidden_dim,
                group=group,
                use_fp32_lamport=lamport_use_fp32,
                create_metadata=True,
            )
        )

        for token_num in token_nums:
            for pattern_code in pattern_codes:
                for launch_with_pdl in launch_with_pdls:
                    for use_oneshot in use_oneshots:
                        for trigger_completion_at_end in trigger_completion_at_ends:
                            for fp32_acc in fp32_accs:
                                if token_num < world_size and not use_oneshot:
                                    continue

                                dist.barrier(group=group)
                                print(
                                    f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-pattern{pattern_code}-pdl{launch_with_pdl}-fp32_acc{fp32_acc}-trigger_completion_at_end{trigger_completion_at_end} start"
                                )
                                dist.barrier(group=group)
                                torch.cuda.synchronize()

                                message_size = token_num * hidden_dim

                                # Calculate token distribution across ranks (matching kernel logic)
                                tokens_per_rank = token_num // world_size
                                remaining_tokens = token_num % world_size
                                token_count_this_rank = tokens_per_rank + (1 if rank < remaining_tokens else 0)
                                output_size = token_count_this_rank * hidden_dim

                                # Create full tensors (simulating all ranks' data)
                                reducescatter_in_full = torch.randn(message_size, dtype=dtype, device=device)
                                residual_in_full = torch.randn(message_size, dtype=dtype, device=device)
                                reducescatter_in = reducescatter_in_full.clone()

                                # Calculate this rank's residual partition based on token distribution
                                start_token_idx = rank * tokens_per_rank + (rank if rank < remaining_tokens else remaining_tokens)
                                residual_in = residual_in_full.view(token_num, hidden_dim)[
                                    start_token_idx : start_token_idx + token_count_this_rank
                                ].flatten()

                                # Keep clones for reference calculation
                                reducescatter_in_clone = reducescatter_in_full.clone()
                                residual_in_clone = residual_in_full.clone()

                                reducescatter_out = torch.zeros(output_size, dtype=dtype, device=device)
                                # residual_out should be the same size as the output (per rank)
                                residual_out = torch.empty(output_size, dtype=dtype, device=device)
                                # norm_out should be the same size as the output (per rank)
                                norm_out = torch.empty(output_size, dtype=dtype, device=device)
                                # For FP8 block-wise quantization, output is in FP8 format
                                quant_out = torch.empty(
                                    output_size, dtype=torch.float8_e4m3fn, device=device
                                )

                                # Scale output for FP8 block-wise quantization (per-token per-group)
                                aligned_size = (token_count_this_rank + 3) // 4 * 4
                                if token_count_this_rank > 0:
                                    scale_out = torch.empty(
                                        (hidden_dim // 128, aligned_size),
                                        device=device,
                                        dtype=torch.float32,
                                    ).permute(1, 0)[:token_count_this_rank, :]
                                else:
                                    scale_out = torch.empty((0, hidden_dim // 128), device=device, dtype=torch.float32)

                                rms_gamma = torch.randn(hidden_dim, dtype=dtype, device=device)
                                scale_factor = None  # Not used for block-wise quantization
                                rms_eps = 1e-3

                                dist.barrier(group=group)

                                # Call the function
                                comm.trtllm_reducescatter_fusion(
                                    reducescatter_in=reducescatter_in,
                                    world_size=world_size,
                                    world_rank=rank,
                                    token_num=token_num,
                                    hidden_dim=hidden_dim,
                                    workspace_ptrs=workspace_tensor,
                                    launch_with_pdl=launch_with_pdl,
                                    use_oneshot=use_oneshot,
                                    trigger_completion_at_end=trigger_completion_at_end,
                                    fp32_acc=fp32_acc,
                                    pattern_code=pattern_code,
                                    reducescatter_out=reducescatter_out,
                                    add_in=None,
                                    residual_in=residual_in,
                                    residual_out=residual_out,
                                    norm_out=norm_out,
                                    quant_out=quant_out,
                                    scale_out=scale_out,
                                    rms_gamma=rms_gamma,
                                    rms_eps=rms_eps,
                                    scale_factor=scale_factor,
                                    layout_code=None,
                                    metadata=workspace_metadata,
                                    num_token_current_rank=token_count_this_rank,
                                )

                                torch.cuda.synchronize()

                                # Calculate reference
                                ref_reducescatter_out = torch.zeros(output_size, dtype=dtype, device=device)
                                input_list = []
                                reducescatter_in_reshaped = reducescatter_in_clone.view(token_num, hidden_dim)
                                for r in range(world_size):
                                    r_tokens_per_rank = token_num // world_size
                                    r_remaining_tokens = token_num % world_size
                                    r_token_count = r_tokens_per_rank + (1 if r < r_remaining_tokens else 0)
                                    r_start_token_idx = r * r_tokens_per_rank + (r if r < r_remaining_tokens else r_remaining_tokens)
                                    r_data = reducescatter_in_reshaped[r_start_token_idx : r_start_token_idx + r_token_count].flatten()
                                    input_list.append(r_data)
                                dist.reduce_scatter(ref_reducescatter_out, input_list, group=group)

                                # Stage 1: ReduceScatter only
                                ref_rs_out = ref_reducescatter_out.clone().view(token_count_this_rank, hidden_dim)

                                # Apply residual addition
                                residual_for_this_rank = residual_in_clone.view(token_num, hidden_dim)[
                                    start_token_idx : start_token_idx + token_count_this_rank
                                ]
                                ref_reducescatter_out = ref_reducescatter_out + residual_for_this_rank.flatten()

                                # Stage 2: After residual addition
                                ref_residual_out = ref_reducescatter_out.clone().view(token_count_this_rank, hidden_dim)

                                # Apply RMSNorm
                                ref_reducescatter_out_reshaped = ref_reducescatter_out.view(token_count_this_rank, hidden_dim)
                                rms_gamma_expanded = rms_gamma.unsqueeze(0).expand_as(ref_reducescatter_out_reshaped)

                                variance = (ref_reducescatter_out_reshaped.to(torch.float32) ** 2).mean(dim=-1, keepdim=True)
                                ref_reducescatter_out_normed = ref_reducescatter_out_reshaped.to(torch.float32) * torch.rsqrt(variance + rms_eps) * rms_gamma_expanded.to(torch.float32)

                                # Stage 3: After RMSNorm
                                ref_norm_out = ref_reducescatter_out_normed.clone()

                                # Stage 4: FP8 Block-wise Quantization
                                fp8_type = torch.float8_e4m3fn
                                fp8_max = torch.finfo(fp8_type).max
                                fp8_min = -fp8_max

                                x = ref_norm_out
                                x_q = torch.empty_like(x, device=x.device, dtype=fp8_type)
                                x_s = torch.empty_like(scale_out)

                                eps = 1e-10
                                if token_count_this_rank > 0:
                                    sgl_per_token_group_quant_fp8(
                                        x, x_q, x_s, 128, eps, fp8_min, fp8_max, scale_ue8m0=False
                                    )
                                ref_quant_out = x_q
                                ref_scale_out = x_s

                                # Compare results
                                tolerance = 8e-2 if dtype == torch.float16 else 8e-1
                                # Dequantize for comparison
                                if token_count_this_rank > 0:
                                    ref_dequanted_out_fp32 = dequantize_fp8(ref_quant_out, ref_scale_out, "K")
                                    dequanted_out_fp32 = dequantize_fp8(quant_out.view(token_count_this_rank, hidden_dim), scale_out, "K")

                                    torch.testing.assert_close(
                                        dequanted_out_fp32,
                                        ref_dequanted_out_fp32,
                                        atol=tolerance,
                                        rtol=1e-2,
                                    )

                                if rank == 0:
                                    print(f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-pattern{pattern_code}-pdl{launch_with_pdl}-fp32_acc{fp32_acc}-trigger_completion_at_end{trigger_completion_at_end} passed")

                                dist.barrier(group=group)

        # Cleanup
        comm.trtllm_destroy_ipc_workspace_for_reduce_scatter_fusion(
            ipc_handles, group=group
        )
        dist.destroy_process_group(group=group)

    except Exception as e:
        print(f"[Rank {rank}] ✗ ERROR occurred:")
        print(f"[Rank {rank}] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def get_open_port():
    """Get an available port."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    except OSError:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
            return s.getsockname()[1]


def multi_process_parallel(
    world_size: int,
    dtype: torch.dtype,
    hidden_dim: int,
    test_target: Any,
    target_args: tuple = (),
) -> None:
    mp.set_start_method("spawn", force=True)

    procs = []
    distributed_init_port = get_open_port()
    for i in range(world_size):
        proc_args = (
            world_size,
            i,
            dtype,
            hidden_dim,
            distributed_init_port,
        ) + target_args
        proc = mp.Process(target=test_target, args=proc_args, name=f"Worker-{i}")
        proc.start()
        procs.append(proc)

    for i in range(world_size):
        procs[i].join()
        assert procs[i].exitcode == 0, (
            f"Process {i} failed with exit code {procs[i].exitcode}"
        )


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hidden_dim", [1024, 2048, 3072, 4096, 7168, 8192])
def test_trtllm_reducescatter_fusion(world_size, dtype, hidden_dim):
    available_gpus = torch.cuda.device_count()
    if world_size > available_gpus:
        pytest.skip(
            f"world_size {world_size} is greater than available_gpus {available_gpus}"
        )
    print(f"Running test for world_size={world_size}")

    multi_process_parallel(
        world_size,
        dtype,
        hidden_dim,
        _run_debug_worker,
        target_args=(),
    )
    print(f"reducescatter fusion tp = {world_size}: OK")


if __name__ == "__main__":
    import sys
    test_trtllm_reducescatter_fusion(8, torch.bfloat16, 1024)
