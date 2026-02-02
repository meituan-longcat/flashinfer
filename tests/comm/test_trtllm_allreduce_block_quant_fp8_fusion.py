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


def all_gather_torch(hidden_states: torch.Tensor, global_num_tokens, rank, group):
    local_global_num_tokens = global_num_tokens
    device = hidden_states.device
    dtype = hidden_states.dtype
    gathered_tensors = [
        torch.empty(num_tokens, hidden_states.shape[-1], dtype=dtype, device=device)
        for num_tokens in local_global_num_tokens
    ]
    torch.distributed.all_gather(gathered_tensors, hidden_states, group=group)
    gathered_tensors = torch.concat(gathered_tensors)
    return gathered_tensors


def get_num_tokens_per_rank(world_size: int, total_tokens_in_group: int) -> list:
    token_list_in_group = []
    for rank in range(0, world_size):
        num_tokens_per_rank = total_tokens_in_group // world_size + (
            1 if (rank < total_tokens_in_group % world_size) else 0
        )
        token_list_in_group.append(num_tokens_per_rank)
    return token_list_in_group


def _run_correctness_worker(world_size, rank, dtype, hidden_dim, distributed_init_port):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    distributed_init_method = f"tcp://localhost:{distributed_init_port}"
    dist.init_process_group(
        backend="nccl",
        init_method=distributed_init_method,
        rank=rank,
        world_size=world_size,
    )
    group = dist.group.WORLD

    try:
        device = torch.device(f"cuda:{rank}")
        token_nums = [1, 3, 4, 15, 16, 33, 128, 256, 1024, 2048]
        pattern_codes = [
            comm.AllReduceFusionPattern.kARResidualRMSNormFP8BlockWiseQuant,
            comm.AllReduceFusionPattern.kARResidualRMSNormPartialOutFP8BlockWiseQuant,
            comm.AllReduceFusionPattern.kARResidualRMSNormPartialOut,
        ]
        launch_with_pdls = [True, False]
        use_oneshots = [True]
        trigger_completion_at_ends = [True, False]
        fp32_accs = [True, False]
        lamport_use_fp32 = dtype == torch.float32
        residual_reduce_scattered_list = [True, False]

        # create workspace for allreduce fusion with metadata
        ipc_handles, workspace_tensor, workspace_metadata = (
            comm.trtllm_create_ipc_workspace_for_all_reduce_fusion(
                rank,
                world_size,
                MAX_TOKEN_NUM,
                hidden_dim,
                group=group,
                use_fp32_lamport=lamport_use_fp32,
                create_metadata=True,  # Get metadata for validation
            )
        )

        test_loop = 5

        for token_num in token_nums:
            for pattern_code in pattern_codes:
                for launch_with_pdl in launch_with_pdls:
                    for use_oneshot in use_oneshots:
                        for trigger_completion_at_end in trigger_completion_at_ends:
                            for fp32_acc in fp32_accs:
                                for (
                                    residual_reduce_scattered
                                ) in residual_reduce_scattered_list:
                                    if token_num < world_size and not use_oneshot:
                                        continue
                                    dist.barrier(group=group)
                                    test_passed = True
                                    print(
                                        f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-pattern{pattern_code}-pdl{launch_with_pdl}-fp32_acc{fp32_acc}-trigger_completion_at_end{trigger_completion_at_end} start"
                                    )
                                    dist.barrier(group=group)
                                    torch.cuda.synchronize()

                                    num_tokens_list = get_num_tokens_per_rank(
                                        world_size, token_num
                                    )
                                    local_residual_token_num = num_tokens_list[rank]
                                    begin_token_ids = sum(num_tokens_list[:rank])
                                    print(
                                        f"rank: {rank} begin_tokens: {begin_token_ids} {local_residual_token_num=}"
                                    )

                                    message_size = token_num * hidden_dim

                                    allreduce_in = torch.randn(
                                        message_size, dtype=dtype, device=device
                                    )
                                    allreduce_in_clone = allreduce_in.clone()

                                    all_reduce_out = torch.zeros(
                                        message_size, dtype=dtype, device=device
                                    )

                                    partial_normed_out_shape = (
                                        local_residual_token_num,
                                        hidden_dim,
                                    )
                                    partial_norm_out = torch.randn(
                                        partial_normed_out_shape, dtype=dtype, device=device
                                    )

                                    if residual_reduce_scattered:
                                        residual_size = (
                                            local_residual_token_num,
                                            hidden_dim,
                                        )
                                        residual_in = torch.randn(
                                            residual_size, dtype=dtype, device=device
                                        ).fill_(0.5)
                                        print(f"{rank=} {residual_in.shape=}")
                                        residual_in_clone = residual_in.clone()
                                        residual_in_clone = all_gather_torch(
                                            residual_in_clone,
                                            num_tokens_list,
                                            rank,
                                            group,
                                        )
                                    else:
                                        residual_in = torch.randn(
                                            message_size, dtype=dtype, device=device
                                        ).fill_(0.5)
                                        residual_in_clone = residual_in.clone()

                                    residual_out = torch.empty_like(residual_in)
                                    norm_out = torch.empty_like(allreduce_in)

                                    quant_out = torch.empty(
                                        message_size,
                                        dtype=torch.float8_e4m3fn,
                                        device=device,
                                    )
                                    x = torch.empty(
                                        token_num, hidden_dim, device=device
                                    )
                                    aligned_size = (x.shape[-2] + 3) // 4 * 4
                                    scale_out = torch.empty(
                                        x.shape[:-2]
                                        + (x.shape[-1] // 128, aligned_size),
                                        device=x.device,
                                        dtype=torch.float32,
                                    ).permute(-1, -2)[: x.shape[-2], :]
                                    rms_gamma = torch.ones(
                                        hidden_dim, dtype=dtype, device=device
                                    )
                                    rms_eps = 1e-3

                                    # warmup
                                    s = torch.cuda.Stream()
                                    s.wait_stream(torch.cuda.current_stream())
                                    with torch.cuda.stream(s):
                                        for _ in range(test_loop):
                                            comm.trtllm_allreduce_fusion(
                                                allreduce_in=allreduce_in,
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
                                                allreduce_out=all_reduce_out,
                                                residual_in=residual_in,
                                                residual_out=residual_out,
                                                norm_out=norm_out,
                                                partial_norm_out=partial_norm_out,
                                                quant_out=quant_out,
                                                scale_out=scale_out,
                                                rms_gamma=rms_gamma,
                                                rms_eps=rms_eps,
                                                scale_factor=None,
                                                layout_code=None,
                                                metadata=workspace_metadata,
                                                residual_reduce_scattered=residual_reduce_scattered,
                                            )

                                    # NOTE: in real case, you dont have to set all optional params. You could set those required by fusion pattern.
                                    # capture
                                    g = torch.cuda.CUDAGraph()
                                    with torch.cuda.graph(g):
                                        for _ in range(test_loop):
                                            comm.trtllm_allreduce_fusion(
                                                allreduce_in=allreduce_in,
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
                                                allreduce_out=all_reduce_out,
                                                residual_in=residual_in,
                                                residual_out=residual_out,
                                                norm_out=norm_out,
                                                partial_norm_out=partial_norm_out,
                                                quant_out=quant_out,
                                                scale_out=scale_out,
                                                rms_gamma=rms_gamma,
                                                rms_eps=rms_eps,
                                                scale_factor=None,
                                                layout_code=None,
                                                metadata=workspace_metadata,
                                                residual_reduce_scattered=residual_reduce_scattered,
                                            )
                                    # replay
                                    g.replay()
                                    torch.cuda.synchronize()

                                    # match shape
                                    all_reduce_out = all_reduce_out.view(
                                        token_num, hidden_dim
                                    )
                                    if residual_reduce_scattered:
                                        residual_out = residual_out.view(
                                            local_residual_token_num, hidden_dim
                                        )
                                    else:
                                        residual_out = residual_out.view(
                                            token_num, hidden_dim
                                        )

                                    norm_out = norm_out.view(token_num, hidden_dim)

                                    torch.cuda.synchronize()

                                    # calculate reference
                                    # allreduce_out
                                    dist.all_reduce(allreduce_in_clone, group=group)
                                    ref_allreduce_out = allreduce_in_clone.clone()
                                    ref_allreduce_out = ref_allreduce_out.view(
                                        token_num, hidden_dim
                                    ).to(torch.float32)

                                    if residual_reduce_scattered:
                                        gathered_residual_out = all_gather_torch(
                                            residual_out, num_tokens_list, rank, group
                                        )

                                    # residual_out
                                    ref_residual_out = (
                                        ref_allreduce_out
                                        + residual_in_clone.view(
                                            token_num, hidden_dim
                                        ).to(torch.float32)
                                    )
                                    # norm_out
                                    variance = (
                                        ref_residual_out.to(torch.float32)
                                        .pow(2)
                                        .mean(dim=-1, keepdim=True)
                                    )
                                    hidden_states = ref_residual_out * torch.rsqrt(
                                        variance + rms_eps
                                    )
                                    ref_norm_out = (
                                        rms_gamma.to(torch.float32) * hidden_states
                                    )
                                    
                                    tolerance = 8e-2 if dtype == torch.float16 else 8e-1
                                    if pattern_code in (
                                        comm.AllReduceFusionPattern.kARResidualRMSNormPartialOutFP8BlockWiseQuant,
                                        comm.AllReduceFusionPattern.kARResidualRMSNormPartialOut,
                                    ):
                                        gathered_norm_out = all_gather_torch(
                                            partial_norm_out.clone().view(local_residual_token_num, hidden_dim), num_tokens_list, rank, group
                                        )
                                        torch.testing.assert_close(
                                            gathered_norm_out.to(torch.float32),
                                            ref_norm_out.to(torch.float32),
                                            atol=tolerance,
                                            rtol=1e-2,
                                        )

                                    # ref block quant out
                                    fp8_type = torch.float8_e4m3fn
                                    fp8_max = torch.finfo(fp8_type).max
                                    fp8_min = -fp8_max
                                    aligned_size = (x.shape[-2] + 3) // 4 * 4
                                    x = ref_norm_out
                                    x_q = torch.empty_like(
                                        x, device=x.device, dtype=fp8_type
                                    )
                                    x_s = torch.empty(
                                        x.shape[:-2]
                                        + (x.shape[-1] // 128, aligned_size),
                                        device=x.device,
                                        dtype=torch.float32,
                                    ).permute(-1, -2)[: x.shape[-2], :]
                                    eps = 1e-10
                                    sgl_per_token_group_quant_fp8(
                                        x,
                                        x_q,
                                        x_s,
                                        128,
                                        eps,
                                        fp8_min,
                                        fp8_max,
                                        scale_ue8m0=False,
                                    )
                                    ref_quant_out = x_q
                                    torch.cuda.synchronize()
                                    # check correctness
                                    tolerance = 8e-2 if dtype == torch.float16 else 8e-1
                                    # compare allreduce_out
                                    if (
                                        pattern_code
                                        == comm.AllReduceFusionPattern.kAllReduce
                                    ):
                                        torch.testing.assert_close(
                                            all_reduce_out.to(torch.float32),
                                            ref_allreduce_out,
                                            atol=tolerance,
                                            rtol=1e-2,
                                        )
                                    elif (
                                        pattern_code
                                        == comm.AllReduceFusionPattern.kARResidualRMSNormFP8BlockWiseQuant
                                    ):
                                        torch.testing.assert_close(
                                            x_s.to(torch.float32),
                                            scale_out.to(torch.float32),
                                            atol=tolerance,
                                            rtol=1e-2,
                                        )
                                        ref_dequanted_out = dequantize_fp8(
                                            ref_quant_out, x_s, "K"
                                        )
                                        dequanted_out = dequantize_fp8(
                                            quant_out.view(token_num, hidden_dim),
                                            scale_out,
                                            "K",
                                        )
                                        torch.testing.assert_close(
                                            ref_dequanted_out.to(torch.bfloat16),
                                            dequanted_out.reshape(
                                                token_num, hidden_dim
                                            ).to(torch.bfloat16),
                                            atol=tolerance,
                                            rtol=1e-2,
                                        )

                                        if residual_reduce_scattered:
                                            torch.testing.assert_close(
                                                gathered_residual_out.to(torch.float32),
                                                ref_residual_out.to(torch.float32),
                                                atol=tolerance,
                                                rtol=1e-2,
                                            )
                                        else:
                                            torch.testing.assert_close(
                                                residual_out.to(torch.float32),
                                                ref_residual_out.to(torch.float32),
                                                atol=tolerance,
                                                rtol=1e-2,
                                            )

                                    dist.barrier(group=group)
                                    if test_passed:
                                        print(
                                            f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-pattern{pattern_code}-pdl{launch_with_pdl}-fp32_acc{fp32_acc}-trigger_completion_at_end{trigger_completion_at_end} passed"
                                        )
                                    else:
                                        print(
                                            f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-pattern{pattern_code}-layout-pdl{launch_with_pdl}-fp32_acc{fp32_acc}-trigger_completion_at_end{trigger_completion_at_end} failed"
                                        )
    finally:
        dist.barrier(group=group)

        comm.trtllm_destroy_ipc_workspace_for_all_reduce_fusion(
            ipc_handles, group=group
        )

        dist.destroy_process_group(group=group)


def get_open_port() -> int:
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
def test_trtllm_allreduce_fusion(world_size, dtype, hidden_dim):
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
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
        _run_correctness_worker,
        target_args=(),
    )
    print(f"allreduce fusion tp = {world_size}: OK")


if __name__ == "__main__":
    test_trtllm_allreduce_fusion(2, torch.bfloat16, 3072)
