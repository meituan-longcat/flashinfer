#!/usr/bin/env python3
"""
Unit test for allgather fusion with RMS normalization and FP8 block-wise quantization.
"""
import multiprocessing as mp
import socket
import sys
import torch
import torch.distributed as dist
import flashinfer.comm as comm
from flashinfer.testing.utils import dequantize_fp8
from sgl_kernel import sgl_per_token_group_quant_fp8


def _run_worker(world_size, rank, dtype, hidden_dim, q_lora_rank, kv_lora_rank, init_port):
    """Worker function for allgather fusion test."""
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{init_port}",
        rank=rank,
        world_size=world_size
    )
    group = dist.group.WORLD

    try:
        # Setup workspace
        ipc_handles, workspace_tensor, workspace_metadata = (
            comm.trtllm_create_ipc_workspace_for_allgather_fusion(
                rank, world_size, 2048, hidden_dim, group=group,
                use_fp32_lamport=(dtype == torch.float32), create_metadata=True,
            )
        )

        # Test parameters
        # Include small token counts (< world_size) to cover edge cases where many ranks have 0 tokens.
        token_nums = [2, 4, 16, 128, 256]
        launch_with_pdls = [True, False]
        use_oneshots = [True]
        trigger_completion_at_ends = [True, False]
        fp32_accs = [True, False]

        qk_rope_head_dim = hidden_dim - q_lora_rank - kv_lora_rank

        for token_num in token_nums:
            for launch_with_pdl in launch_with_pdls:
                for use_oneshot in use_oneshots:
                    for trigger_completion_at_end in trigger_completion_at_ends:
                        for fp32_acc in fp32_accs:
                            dist.barrier(group=group)
                            print(
                                f"[Rank {rank}] test token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-"
                                f"pdl{launch_with_pdl}-oneshot{use_oneshot}-"
                                f"trigger_completion{trigger_completion_at_end}-fp32_acc{fp32_acc} start"
                            )
                            dist.barrier(group=group)
                            torch.cuda.synchronize()

                            # Calculate token distribution across ranks
                            tokens_per_rank = token_num // world_size
                            remaining_tokens = token_num % world_size
                            token_count_this_rank = tokens_per_rank + (1 if rank < remaining_tokens else 0)
                            total_tokens = token_num

                            # Create input data for this rank
                            allgather_in = torch.randn(token_count_this_rank, hidden_dim, dtype=dtype, device=device)

                            # Output tensors
                            allgather_out = torch.zeros(total_tokens, hidden_dim, dtype=dtype, device=device)
                            x_norm_out = torch.zeros(total_tokens, q_lora_rank, dtype=dtype, device=device)
                            y_norm_out_base = torch.zeros(
                                total_tokens, hidden_dim, dtype=dtype, device=device
                            )
                            y_norm_out = y_norm_out_base[
                                :, q_lora_rank : q_lora_rank + kv_lora_rank
                            ]
                            quant_out = torch.zeros(total_tokens, q_lora_rank, dtype=torch.float8_e4m3fn, device=device)

                            # Scale output setup for FP8 block-wise quantization
                            aligned_size = (total_tokens + 3) // 4 * 4
                            if total_tokens > 0:
                                scale_out = torch.empty(
                                    (q_lora_rank // 128, aligned_size), device=device, dtype=torch.float32
                                ).permute(1, 0)[:total_tokens, :]
                            else:
                                scale_out = torch.empty((0, q_lora_rank // 128), device=device, dtype=torch.float32)

                            # Create RMS gamma weights
                            x_rms_gamma = torch.randn(q_lora_rank, dtype=dtype, device=device)
                            y_rms_gamma = torch.randn(kv_lora_rank, dtype=dtype, device=device)
                            x_rms_eps = 1e-6
                            y_rms_eps = 1e-6

                            dist.barrier(group=group)

                            # Kernel execution with fusion
                            comm.trtllm_allgather_fusion(
                                allgather_in=allgather_in,
                                world_size=world_size,
                                world_rank=rank,
                                hidden_dim=hidden_dim,
                                workspace_ptrs=workspace_tensor,
                                launch_with_pdl=launch_with_pdl,
                                use_oneshot=use_oneshot,
                                trigger_completion_at_end=trigger_completion_at_end,
                                fp32_acc=fp32_acc,
                                pattern_code=comm.AllGatherFusionPattern.kAllGatherfusedRMSFP8BlockWiseQuant,
                                num_token_current_rank=token_count_this_rank,
                                num_token_all_group=total_tokens,
                                allgather_out=allgather_out,
                                x_norm_out=x_norm_out,
                                y_norm_out=y_norm_out,
                                quant_out=quant_out,
                                scale_out=scale_out,
                                x_rms_gamma=x_rms_gamma,
                                y_rms_gamma=y_rms_gamma,
                                x_rms_eps=x_rms_eps,
                                y_rms_eps=y_rms_eps,
                                q_lora_rank=q_lora_rank,
                                kv_lora_rank=kv_lora_rank,
                                qk_rope_head_dim=qk_rope_head_dim,
                            )
                            torch.cuda.synchronize()

                            # Reference calculation using PyTorch distributed
                            gathered_list = [None] * world_size
                            dist.all_gather_object(gathered_list, allgather_in, group=group)
                            gathered_list = [t.to(device) for t in gathered_list]
                            ref_allgather_out = torch.cat(gathered_list, dim=0)

                            # Stage 1: AllGather verification
                            torch.testing.assert_close(
                                allgather_out,
                                ref_allgather_out,
                                atol=1e-5,
                                rtol=1e-5,
                            )

                            # Stage 2: RMS Normalization for Q LoRA (x_norm_out)
                            ref_x_norm = ref_allgather_out[:, :q_lora_rank].float()
                            var_x = (ref_x_norm ** 2).mean(dim=-1, keepdim=True)
                            ref_x_norm = ref_x_norm * torch.rsqrt(var_x + x_rms_eps) * x_rms_gamma.float()
                            ref_x_norm_out = ref_x_norm.to(dtype)

                            torch.testing.assert_close(
                                x_norm_out,
                                ref_x_norm_out,
                                atol=1e-2,
                                rtol=1e-2,
                            )

                            # Stage 3: RMS Normalization for KV LoRA (y_norm_out)
                            ref_y_norm = ref_allgather_out[:, q_lora_rank:q_lora_rank + kv_lora_rank].float()
                            var_y = (ref_y_norm ** 2).mean(dim=-1, keepdim=True)
                            ref_y_norm = ref_y_norm * torch.rsqrt(var_y + y_rms_eps) * y_rms_gamma.float()
                            ref_y_norm_out = ref_y_norm.to(dtype)

                            torch.testing.assert_close(
                                y_norm_out,
                                ref_y_norm_out,
                                atol=1e-2,
                                rtol=1e-2,
                            )

                            # Stage 4: FP8 BlockWise Quantization
                            ref_quant = torch.empty_like(ref_x_norm_out, dtype=torch.float8_e4m3fn)
                            ref_scale = torch.empty_like(scale_out)

                            if total_tokens > 0:
                                sgl_per_token_group_quant_fp8(
                                    ref_x_norm_out, ref_quant, ref_scale, 128, 1e-10, -448.0, 448.0, False
                                )

                            # Verification with dequantization
                            if total_tokens > 0:
                                deq_out = dequantize_fp8(quant_out.view(total_tokens, q_lora_rank), scale_out, "K").float()
                                ref_deq = dequantize_fp8(ref_quant, ref_scale, "K").float()

                                tolerance = 8e-2 if dtype == torch.float16 else 8e-1
                                torch.testing.assert_close(
                                    deq_out,
                                    ref_deq,
                                    atol=tolerance,
                                    rtol=1e-2,
                                )

                            if rank == 0:
                                print(
                                    f"[Rank {rank}] test token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-"
                                    f"pdl{launch_with_pdl}-oneshot{use_oneshot}-"
                                    f"trigger_completion{trigger_completion_at_end}-fp32_acc{fp32_acc} PASSED"
                                )

                            dist.barrier(group=group)

        # Cleanup
        comm.trtllm_destroy_ipc_workspace_for_allgather_fusion(ipc_handles, group=group)
        dist.destroy_process_group()

    except Exception as e:
        print(f"[Rank {rank}] ✗ ERROR occurred:")
        print(f"[Rank {rank}] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def _run_worker_rms_only(world_size, rank, dtype, hidden_dim, q_lora_rank, kv_lora_rank, init_port):
    """Worker function for allgather fusion test with RMS normalization only (no quantization)."""
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{init_port}",
        rank=rank,
        world_size=world_size
    )
    group = dist.group.WORLD

    try:
        # Setup workspace
        ipc_handles, workspace_tensor, workspace_metadata = (
            comm.trtllm_create_ipc_workspace_for_allgather_fusion(
                rank, world_size, 2048, hidden_dim, group=group,
                use_fp32_lamport=(dtype == torch.float32), create_metadata=True,
            )
        )

        # Test parameters
        token_nums = [2, 4, 16, 128, 256]
        launch_with_pdls = [True, False]
        use_oneshots = [True]
        trigger_completion_at_ends = [True, False]
        fp32_accs = [True, False]

        qk_rope_head_dim = hidden_dim - q_lora_rank - kv_lora_rank

        for token_num in token_nums:
            for launch_with_pdl in launch_with_pdls:
                for use_oneshot in use_oneshots:
                    for trigger_completion_at_end in trigger_completion_at_ends:
                        for fp32_acc in fp32_accs:
                            dist.barrier(group=group)
                            print(
                                f"[Rank {rank}] test RMS_ONLY token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-"
                                f"pdl{launch_with_pdl}-oneshot{use_oneshot}-"
                                f"trigger_completion{trigger_completion_at_end}-fp32_acc{fp32_acc} start"
                            )
                            dist.barrier(group=group)
                            torch.cuda.synchronize()

                            # Calculate token distribution across ranks
                            tokens_per_rank = token_num // world_size
                            remaining_tokens = token_num % world_size
                            token_count_this_rank = tokens_per_rank + (1 if rank < remaining_tokens else 0)
                            total_tokens = token_num

                            # Create input data for this rank
                            allgather_in = torch.randn(token_count_this_rank, hidden_dim, dtype=dtype, device=device)

                            # Output tensors (no quantization outputs)
                            allgather_out = torch.zeros(total_tokens, hidden_dim, dtype=dtype, device=device)
                            x_norm_out = torch.zeros(total_tokens, q_lora_rank, dtype=dtype, device=device)
                            # y_norm_out can be a non-contiguous view (e.g. a slice into a larger buffer).
                            # Use a strided view here to validate the kernel writes correctly with stride.
                            y_norm_out_base = torch.zeros(
                                total_tokens, hidden_dim, dtype=dtype, device=device
                            )
                            y_norm_out = y_norm_out_base[
                                :, q_lora_rank : q_lora_rank + kv_lora_rank
                            ]

                            # Create RMS gamma weights
                            x_rms_gamma = torch.randn(q_lora_rank, dtype=dtype, device=device)
                            y_rms_gamma = torch.randn(kv_lora_rank, dtype=dtype, device=device)
                            x_rms_eps = 1e-6
                            y_rms_eps = 1e-6

                            dist.barrier(group=group)

                            # Kernel execution with fusion (RMS only, no quantization)
                            comm.trtllm_allgather_fusion(
                                allgather_in=allgather_in,
                                world_size=world_size,
                                world_rank=rank,
                                hidden_dim=hidden_dim,
                                workspace_ptrs=workspace_tensor,
                                launch_with_pdl=launch_with_pdl,
                                use_oneshot=use_oneshot,
                                trigger_completion_at_end=trigger_completion_at_end,
                                fp32_acc=fp32_acc,
                                pattern_code=comm.AllGatherFusionPattern.kAllGatherfusedRMS,
                                num_token_current_rank=token_count_this_rank,
                                num_token_all_group=total_tokens,
                                allgather_out=allgather_out,
                                x_norm_out=x_norm_out,
                                y_norm_out=y_norm_out,
                                quant_out=None,  # No quantization
                                scale_out=None,  # No quantization
                                x_rms_gamma=x_rms_gamma,
                                y_rms_gamma=y_rms_gamma,
                                x_rms_eps=x_rms_eps,
                                y_rms_eps=y_rms_eps,
                                q_lora_rank=q_lora_rank,
                                kv_lora_rank=kv_lora_rank,
                                qk_rope_head_dim=qk_rope_head_dim,
                            )
                            torch.cuda.synchronize()

                            # Reference calculation using PyTorch distributed
                            gathered_list = [None] * world_size
                            dist.all_gather_object(gathered_list, allgather_in, group=group)
                            gathered_list = [t.to(device) for t in gathered_list]
                            ref_allgather_out = torch.cat(gathered_list, dim=0)

                            # Stage 1: AllGather verification
                            torch.testing.assert_close(
                                allgather_out,
                                ref_allgather_out,
                                atol=1e-5,
                                rtol=1e-5,
                            )

                            # Stage 2: RMS Normalization for Q LoRA (x_norm_out)
                            ref_x_norm = ref_allgather_out[:, :q_lora_rank].float()
                            var_x = (ref_x_norm ** 2).mean(dim=-1, keepdim=True)
                            ref_x_norm = ref_x_norm * torch.rsqrt(var_x + x_rms_eps) * x_rms_gamma.float()
                            ref_x_norm_out = ref_x_norm.to(dtype)

                            torch.testing.assert_close(
                                x_norm_out,
                                ref_x_norm_out,
                                atol=1e-2,
                                rtol=1e-2,
                            )

                            # Stage 3: RMS Normalization for KV LoRA (y_norm_out)
                            ref_y_norm = ref_allgather_out[:, q_lora_rank:q_lora_rank + kv_lora_rank].float()
                            var_y = (ref_y_norm ** 2).mean(dim=-1, keepdim=True)
                            ref_y_norm = ref_y_norm * torch.rsqrt(var_y + y_rms_eps) * y_rms_gamma.float()
                            ref_y_norm_out = ref_y_norm.to(dtype)

                            torch.testing.assert_close(
                                y_norm_out,
                                ref_y_norm_out,
                                atol=1e-2,
                                rtol=1e-2,
                            )

                            if rank == 0:
                                print(
                                    f"[Rank {rank}] test RMS_ONLY token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-"
                                    f"pdl{launch_with_pdl}-oneshot{use_oneshot}-"
                                    f"trigger_completion{trigger_completion_at_end}-fp32_acc{fp32_acc} PASSED"
                                )

                            dist.barrier(group=group)

        # Cleanup
        comm.trtllm_destroy_ipc_workspace_for_allgather_fusion(ipc_handles, group=group)
        dist.destroy_process_group()

    except Exception as e:
        print(f"[Rank {rank}] ✗ ERROR occurred:")
        print(f"[Rank {rank}] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def get_open_port():
    """Get an available port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def multi_process_parallel(world_size, dtype, hidden_dim, q_lora_rank, kv_lora_rank):
    """Run test in multiple processes."""
    mp.set_start_method("spawn", force=True)

    procs = []
    init_port = get_open_port()
    for i in range(world_size):
        proc_args = (world_size, i, dtype, hidden_dim, q_lora_rank, kv_lora_rank, init_port)
        proc = mp.Process(target=_run_worker, args=proc_args, name=f"Worker-{i}")
        proc.start()
        procs.append(proc)

    for i in range(world_size):
        procs[i].join()
        assert procs[i].exitcode == 0, f"Process {i} failed with exit code {procs[i].exitcode}"


def test_trtllm_allgather_fusion_rms_fp8_blockwise():
    """Test allgather fusion with RMS normalization and FP8 block-wise quantization."""
    world_size = 8
    dtype = torch.bfloat16
    hidden_dim = 2112
    q_lora_rank = 1536
    kv_lora_rank = 512

    available_gpus = torch.cuda.device_count()
    if world_size > available_gpus:
        print(f"Skipping test: world_size {world_size} > available_gpus {available_gpus}")
        return

    print(f"Running test for world_size={world_size}")

    multi_process_parallel(world_size, dtype, hidden_dim, q_lora_rank, kv_lora_rank)

    print(f"allgather fusion tp = {world_size}: OK")


def test_trtllm_allgather_fusion_rms_only():
    """Test allgather fusion with RMS normalization only (no quantization)."""
    world_size = 8
    dtype = torch.bfloat16
    hidden_dim = 2112
    q_lora_rank = 1536
    kv_lora_rank = 512

    available_gpus = torch.cuda.device_count()
    if world_size > available_gpus:
        print(f"Skipping test: world_size {world_size} > available_gpus {available_gpus}")
        return

    print(f"Running RMS-only test for world_size={world_size}")

    mp.set_start_method("spawn", force=True)

    procs = []
    init_port = get_open_port()
    for i in range(world_size):
        proc_args = (world_size, i, dtype, hidden_dim, q_lora_rank, kv_lora_rank, init_port)
        proc = mp.Process(target=_run_worker_rms_only, args=proc_args, name=f"Worker-RMS-{i}")
        proc.start()
        procs.append(proc)

    for i in range(world_size):
        procs[i].join()
        assert procs[i].exitcode == 0, f"Process {i} failed with exit code {procs[i].exitcode}"

    print(f"allgather fusion RMS-only tp = {world_size}: OK")


if __name__ == "__main__":
    test_trtllm_allgather_fusion_rms_fp8_blockwise()
    test_trtllm_allgather_fusion_rms_only()
