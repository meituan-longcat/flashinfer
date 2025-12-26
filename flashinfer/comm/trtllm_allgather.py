"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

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


class AllGatherFusionPattern:
    # Basic all-gather pattern
    kAllGather = 0
    # allgather + fused rms (without quantization)
    kAllGatherfusedRMS = 1
    # allgather + fused rms + quant (地址变动)
    kAllGatherfusedRMSFP8BlockWiseQuant = 2


BarrierFlagCount = 256
MAX_COMM_SIZE = 2147483647 & ~((1 << 21) - 1)


@functools.cache
def get_trtllm_allgather_module():
    module = gen_trtllm_comm_module().build_and_load()

    @register_custom_op(
        "flashinfer::trtllm_allgather_fusion",
        mutates_args=[
            "allgather_in",
            "world_size",
            "world_rank",
            "hidden_dim",
            "workspace_ptrs",
            "launch_with_pdl",
            "use_oneshot",
            "trigger_completion_at_end",
            "fp32_acc",
            "pattern_code",
            "num_token_current_rank",
            "num_token_all_group",
            "allgather_out",
            "x_norm_out",
            "y_norm_out",
            "quant_out",
            "scale_out",
            "x_rms_gamma",
            "y_rms_gamma",
            "x_rms_eps",
            "y_rms_eps",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_rope_head_dim",
        ],
    )
    def trtllm_allgather_fusion(
        allgather_in: torch.Tensor,
        world_size: int,
        world_rank: int,
        hidden_dim: int,
        workspace_ptrs: torch.Tensor,
        launch_with_pdl: bool,
        use_oneshot: bool,
        trigger_completion_at_end: bool,
        fp32_acc: bool,
        pattern_code: AllGatherFusionPattern,
        num_token_current_rank: int,
        num_token_all_group: int,
        allgather_out: torch.Tensor,
        x_norm_out: Optional[torch.Tensor],
        y_norm_out: Optional[torch.Tensor],
        quant_out: Optional[torch.Tensor],
        scale_out: Optional[torch.Tensor],
        x_rms_gamma: Optional[torch.Tensor],
        y_rms_gamma: Optional[torch.Tensor],
        x_rms_eps: Optional[float],
        y_rms_eps: Optional[float],
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
    ) -> None:
        module.trtllm_allgather_fusion(
            allgather_in,
            world_size,
            world_rank,
            hidden_dim,
            workspace_ptrs,
            launch_with_pdl,
            use_oneshot,
            trigger_completion_at_end,
            fp32_acc,
            pattern_code,
            num_token_current_rank,
            num_token_all_group,
            allgather_out,
            x_norm_out,
            y_norm_out,
            quant_out,
            scale_out,
            x_rms_gamma,
            y_rms_gamma,
            x_rms_eps,
            y_rms_eps,
            q_lora_rank,
            kv_lora_rank,
            qk_rope_head_dim,
        )

    return SimpleNamespace(
        trtllm_allgather_fusion=trtllm_allgather_fusion,
    )


_use_oneshot_heuristics = {
    2: 256,
    4: 128,
    8: 64,
    16: 32,
}


def _should_use_oneshot(token_num: int, hidden_dim: int, dtype: torch.dtype, world_size: int) -> bool:
    comm_size_mb = (
        token_num * hidden_dim * 2 * world_size * dtype.itemsize / 1024 / 1024
    )
    return comm_size_mb <= _use_oneshot_heuristics.get(world_size, 0)


def trtllm_create_ipc_workspace_for_allgather_fusion(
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


def trtllm_destroy_ipc_workspace_for_allgather_fusion(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    for ipc_handle in workspace:
        free_shared_buffer(ipc_handle, group)


def trtllm_allgather_fusion(
    allgather_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    launch_with_pdl: bool,
    trigger_completion_at_end: bool,
    num_token_current_rank: int,
    allgather_out: torch.Tensor,
    num_token_all_group: int,
    pattern_code: AllGatherFusionPattern = AllGatherFusionPattern.kAllGather,
    use_oneshot: Optional[bool] = None,
    fp32_acc: bool = False,
    x_norm_out: Optional[torch.Tensor] = None,
    y_norm_out: Optional[torch.Tensor] = None,
    quant_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
    x_rms_gamma: Optional[torch.Tensor] = None,
    y_rms_gamma: Optional[torch.Tensor] = None,
    x_rms_eps: Optional[float] = 1e-6,
    y_rms_eps: Optional[float] = 1e-6,
    q_lora_rank: int = 0,
    kv_lora_rank: int = 0,
    qk_rope_head_dim: int = 0,
) -> None:
    """
    All-gather fusion kernel.

    Parameters:
    - allgather_in: the input tensor. [num_token_current_rank, hidden_dim]
    - world_size: the size of the process group.
    - world_rank: the rank of the current process.
    - hidden_dim: the dimension of the hidden states.
    - workspace_ptrs: the workspace pointers.
    - launch_with_pdl: whether to launch with pdl.
    - trigger_completion_at_end: whether to trigger completion at the end.
    - num_token_current_rank: the number of tokens in this rank (required).
    - allgather_out: the output tensor. [num_token_all_group, hidden_dim]
    - num_token_all_group: the total number of tokens in the sequence (across all ranks) (required).
    - pattern_code: the pattern code.
    - use_oneshot: whether to use oneshot. If None, internal heuristics will be used.
    - q_lora_rank: the LoRA rank for Q. Default: 0.
    - kv_lora_rank: the LoRA rank for KV. Default: 0.
    - qk_rope_head_dim: the head dimension for QK RoPE. Default: 0.
    """
    # Validate parameters
    assert q_lora_rank % 128 == 0, (
        f"q_lora_rank ({q_lora_rank}) must be divisible by block_size (128)"
    )
    assert hidden_dim <= 2112, (
        f"hidden_dim ({hidden_dim}) must be <= 2112"
    )

    # Validate that q_lora_rank + kv_lora_rank + qk_rope_head_dim equals hidden_dim
    total_rank = q_lora_rank + kv_lora_rank + qk_rope_head_dim
    assert total_rank == hidden_dim, (
        f"q_lora_rank ({q_lora_rank}) + kv_lora_rank ({kv_lora_rank}) + "
        f"qk_rope_head_dim ({qk_rope_head_dim}) must equal hidden_dim ({hidden_dim}), "
        f"but got {total_rank}"
    )

    if use_oneshot is None:
        use_oneshot = _should_use_oneshot(
            num_token_all_group, hidden_dim, allgather_in.dtype, world_size
        )

    required_lamport_comm_size = (
        num_token_all_group * hidden_dim * 2
        if allgather_in.dtype != torch.float32
        else num_token_all_group * hidden_dim * 4
    )

    if required_lamport_comm_size > MAX_COMM_SIZE and use_oneshot:
        logging.warning(
            f"required_lamport_comm_size {required_lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}. Cannot use oneshot in this case."
        )
        use_oneshot = False

    get_trtllm_allgather_module().trtllm_allgather_fusion(
        allgather_in=allgather_in,
        world_size=world_size,
        world_rank=world_rank,
        hidden_dim=hidden_dim,
        workspace_ptrs=workspace_ptrs,
        launch_with_pdl=launch_with_pdl,
        use_oneshot=use_oneshot,
        trigger_completion_at_end=trigger_completion_at_end,
        fp32_acc=fp32_acc,
        pattern_code=pattern_code,
        num_token_current_rank=num_token_current_rank,
        num_token_all_group=num_token_all_group,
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
