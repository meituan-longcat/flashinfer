import functools
import logging
from ctypes import c_void_p, cast
from types import SimpleNamespace
from typing import List, Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..jit.comm import gen_trtllm_comm_module
from ..utils import register_custom_op, round_up
from .cuda_ipc import create_shared_buffer, cudart, free_shared_buffer


BarrierFlagCount = 256
MAX_COMM_SIZE = 2147483647 & ~((1 << 21) - 1)


@functools.cache
def get_allgather_module():
    module = gen_trtllm_comm_module().build_and_load()

    @register_custom_op(
        "flashinfer::simple_all_gather",
        mutates_args=[
            "allgather_in",
            "world_size",
            "world_rank",
            "token_num",
            "hidden_dim",
            "workspace_ptrs",
            "launch_with_pdl",
            "trigger_completion_at_end",
            "max_num_tokens",
            "allgather_out",
            "max_sm_to_use"
        ],
    )
    def simple_all_gather(
        allgather_in: torch.Tensor,
        world_size: int,
        world_rank: int,
        token_num: int,
        hidden_size: int,
        workspace_ptrs: torch.Tensor,
        launch_with_pdl: bool,
        trigger_completion_at_end: bool,
        max_num_tokens: int,
        allgather_out: torch.Tensor,
        max_sm_to_use: int
    ) -> None:
        module.simple_all_gather(
            allgather_in,
            world_size,
            world_rank,
            token_num,
            hidden_size,
            workspace_ptrs,
            launch_with_pdl,
            trigger_completion_at_end,
            max_num_tokens,
            allgather_out,
            max_sm_to_use
        )

    return SimpleNamespace(
        simple_all_gather=simple_all_gather,
    )



def create_ipc_workspace_for_allgather(
    tp_rank: int,
    tp_size: int,
    max_token_num: int,
    hidden_dim,
    use_fp32_lamport: bool = False,
    group: Optional[ProcessGroup] = None,
    create_metadata: bool = False,
) -> Union[
    Tuple[List[List[int]], torch.Tensor], Tuple[List[List[int]], torch.Tensor, dict]
]:
    """
    Parameters:
    - tp_rank: the rank of the current process.
    - tp_size: the size of the process group.
    - max_token_num: the maximum number of tokens in a sequence.
    - hidden_dim: the dimension of the hidden states.
    - use_fp32_lamport: if True, we will use fp32 datatype in all-gather fusion.
    - group: the process group to use.
    - create_metadata: if True, return metadata dict as third element (default: False).

    Returns:
    - If create_metadata=False: (ipc_handles, workspace_tensor)
    - If create_metadata=True: (ipc_handles, workspace_tensor, metadata)
    """

    # For all_gather, we only need buffer size equal to total output size.
    buffer_size = max_token_num * hidden_dim * 2
    flag_size = tp_size * BarrierFlagCount * 4
    lamport_comm_size = (
        max_token_num * hidden_dim * 2
        if not use_fp32_lamport
        else max_token_num * hidden_dim * 4
    )
    
    if lamport_comm_size > MAX_COMM_SIZE:
        logging.warning(
            f"warning: lamport_comm_size {lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}, set to MAX_COMM_SIZE"
        )
        lamport_comm_size = MAX_COMM_SIZE

    lamport_buffer_size = lamport_comm_size * 3

    ipc_handles: List[List[int]] = list()
    for size in [buffer_size, flag_size, lamport_buffer_size]:
        # all sizes should be aligned to 1LU << 21 bytes (2MB)
        aligned_size = round_up(size, 1 << 21)
        ipc_handles.append(create_shared_buffer(aligned_size, group))
    
    # Initialize lamport buffer
    aligned_lamport_buffer_size = round_up(lamport_buffer_size, 1 << 21)
    if use_fp32_lamport:
        from .trtllm_ar import trtllm_lamport_initialize
        trtllm_lamport_initialize(
            ipc_handles[2][tp_rank], aligned_lamport_buffer_size // 4, torch.float32
        )
    else:
        from .trtllm_ar import trtllm_lamport_initialize
        trtllm_lamport_initialize(
            ipc_handles[2][tp_rank], aligned_lamport_buffer_size // 2, torch.float16
        )

    # initialize workspace
    workspace = list()
    # add ipc handles to workspace
    for ipc_handle in ipc_handles:
        for rank in range(tp_size):
            workspace.append(ipc_handle[rank])

    # add flags to workspace
    # malloc cuda memory of int32_t * 5
    flag_ptr = cudart.cudaMalloc(5 * 4)
    # initialize the flag to [0,0,0,lamport_comm_size,0]
    cudart.cudaMemset(flag_ptr, 0, 5 * 4)
    # Set flag_ptr[3] = lamport_comm_size
    lamport_comm_size_bytes = lamport_comm_size.to_bytes(4, byteorder="little")
    cudart.cudaMemcpy(
        c_void_p(flag_ptr.value + 3 * 4), cast(lamport_comm_size_bytes, c_void_p), 4
    )
    workspace.append(flag_ptr.value)

    # Store workspace pointers in device tensor
    workspace_tensor = torch.tensor(
        workspace, dtype=torch.int64, device=torch.device("cuda")
    )

    dist.barrier(group=group)  # must sync after create_workspace

    if create_metadata:
        metadata = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "max_token_num": max_token_num,
            "hidden_dim": hidden_dim,
            "use_fp32_lamport": use_fp32_lamport,
            "buffer_size": buffer_size,
            "flag_size": flag_size,
            "lamport_comm_size": lamport_comm_size,
        }
        return ipc_handles, workspace_tensor, metadata
    else:
        return ipc_handles, workspace_tensor


def destroy_ipc_workspace_for_allgather(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    for ipc_handle in workspace:
        free_shared_buffer(ipc_handle, group)


def simple_all_gather(
    allgather_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_size: int,
    workspace_ptrs: torch.Tensor,
    launch_with_pdl: bool,
    trigger_completion_at_end: bool,
    max_num_tokens: int,
    allgather_out: torch.Tensor,
    max_sm_to_use: int = None
) -> None:

    required_lamport_comm_size = (
        token_num * hidden_size* 2
        if allgather_in.dtype != torch.float32
        else token_num * hidden_size * 4
    )

    if required_lamport_comm_size > MAX_COMM_SIZE:
        logging.warning(
            f"required_lamport_comm_size {required_lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}. Cannot use oneshot in this case."
        )

    get_allgather_module().simple_all_gather(
        allgather_in=allgather_in,
        token_num=token_num,
        world_size=world_size,
        world_rank=world_rank,
        hidden_size=hidden_size,
        workspace_ptrs=workspace_ptrs,
        launch_with_pdl=launch_with_pdl,
        trigger_completion_at_end=trigger_completion_at_end,
        allgather_out=allgather_out,
        max_num_tokens=max_num_tokens,
        max_sm_to_use=max_sm_to_use,
    )
