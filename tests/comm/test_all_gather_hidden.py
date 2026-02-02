import multiprocessing as mp
import socket
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

import flashinfer.comm as comm

# Usage: test var
MAX_TOKEN_NUM = 128

def torch_all_gather(input_, world_size, dim=-1):
    if dim < 0:
        dim += input_.dim()
    input_size = input_.size()
    output_size = (input_size[0] * world_size,) + input_size[1:]
    # Allocate output tensor.
    output_tensor = torch.empty(
        output_size, dtype=input_.dtype, device=input_.device
    )
    # All-gather.
    dist.all_gather_into_tensor(output_tensor, input_)
    # Reshape
    output_tensor = output_tensor.reshape((world_size,) + input_size)
    output_tensor = output_tensor.movedim(0, dim)
    output_tensor = output_tensor.reshape(
        input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
    )
    return output_tensor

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
        token_nums = [54, 14, 65, 1, 3, 4, 15, 128]
        launch_with_pdls = [True, False]
        use_oneshots = [True]
        trigger_completion_at_ends = [True, False]
        # create workspace for allreduce fusion with metadata
        ipc_handles, workspace_tensor, workspace_metadata = (
            comm.create_ipc_workspace_for_allgather(
                rank,
                world_size,
                MAX_TOKEN_NUM,
                hidden_dim * world_size,
                group=group,
                create_metadata=True,  # Get metadata for validation
            )
        )

        test_loop = 5

        for token_num in token_nums:
                for launch_with_pdl in launch_with_pdls:
                    for use_oneshot in use_oneshots:
                        for trigger_completion_at_end in trigger_completion_at_ends:
                                    if token_num < world_size and not use_oneshot:
                                        continue
                                    dist.barrier(group=group)
                                    test_passed = True
                                    print(
                                        f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-pdl{launch_with_pdl}-trigger_completion_at_end{trigger_completion_at_end} start"
                                    )
                                    dist.barrier(group=group)
                                    torch.cuda.synchronize()
                                    allgather_in= torch.randn(
                                        (token_num, hidden_dim), dtype=dtype, device=device
                                    )
                                    allgather_in_clone = allgather_in.clone()

                                    allgather_out = torch.zeros(
                                        (token_num, hidden_dim * world_size), dtype=dtype, device=device
                                    )
                                    ref_allgather_out = allgather_out.clone()

                                    # warmup
                                    s = torch.cuda.Stream()
                                    s.wait_stream(torch.cuda.current_stream())
                                    with torch.cuda.stream(s):
                                        for _ in range(test_loop):
                                            comm.simple_all_gather(
                                                allgather_in=allgather_in,
                                                world_size=world_size,
                                                world_rank=rank,
                                                token_num=token_num,
                                                hidden_size=hidden_dim,
                                                workspace_ptrs=workspace_tensor,
                                                allgather_out=allgather_out,
                                                launch_with_pdl=launch_with_pdl,
                                                trigger_completion_at_end=trigger_completion_at_end,
                                                max_num_tokens=MAX_TOKEN_NUM
                                            )

                                    # NOTE: in real case, you dont have to set all optional params. You could set those required by fusion pattern.
                                    # capture
                                    g = torch.cuda.CUDAGraph()
                                    with torch.cuda.graph(g):
                                        for _ in range(test_loop):
                                            comm.simple_all_gather(
                                                launch_with_pdl=launch_with_pdl,
                                                trigger_completion_at_end=trigger_completion_at_end,
                                                allgather_in=allgather_in,
                                                world_size=world_size,
                                                world_rank=rank,
                                                token_num=token_num,
                                                hidden_size=hidden_dim,
                                                workspace_ptrs=workspace_tensor,
                                                allgather_out=allgather_out,
                                                max_num_tokens=MAX_TOKEN_NUM
                                            )
                                    # replay
                                    g.replay()
                                    torch.cuda.synchronize()

                                    # match shape
                                    allgather_out = allgather_out.view(
                                        token_num, hidden_dim * world_size
                                    )

                                    ref_allgather_out = torch_all_gather(allgather_in_clone, world_size=world_size, dim=-1)

                                    torch.cuda.synchronize()

                                    assert torch.equal(ref_allgather_out.to(torch.float32), allgather_out.to(torch.float32)), f"{ref_allgather_out=} \n {allgather_out=} \n"
                                    dist.barrier(group=group)
                                    if test_passed:
                                        print(
                                            f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-pdl{launch_with_pdl}-trigger_completion_at_end{trigger_completion_at_end} passed"
                                        )
                                    else:
                                        print(
                                            f"test RANK {rank}: token{token_num}-hidden_dim{hidden_dim}-dtype{dtype}-layout-pdl{launch_with_pdl}-trigger_completion_at_end{trigger_completion_at_end} failed"
                                        )
    finally:
        dist.barrier(group=group)

        comm.destroy_ipc_workspace_for_allgather(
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
def test_allgather(world_size, dtype, hidden_dim):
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
    print(f"all gather hidden tp = {world_size}: OK")


if __name__ == "__main__":
    test_allgather(8, torch.bfloat16, 16384)