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
from typing_extensions import deprecated

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..jit.comm import gen_trtllm_comm_module
from ..utils import register_custom_op, round_up
from .cuda_ipc import create_shared_buffer, cudart, free_shared_buffer


class ReduceScatterFusionPattern:
    # Basic reduce-scatter pattern
    kReduceScatter = 0
    # Reduce-scatter followed by residual add and RMS norm
    kRSResidualRMSNorm = 1
    # Reduce-scatter followed by residual add, RMS norm and FP8 quantization
    kRSResidualRMSNormFP8Quant = 2
    # Reduce-scatter followed by residual add, RMS norm and FP4 quantization
    kRSResidualRMSNormFP4Quant = 3
    # Reduce-scatter followed by residual add, RMS norm and FP8 quantization, with norm output
    kRSResidualRMSNormOutFP8Quant = 4
    # Reduce-scatter followed by residual add, RMS norm and FP4 quantization, with norm output
    kRSResidualRMSNormOutFP4Quant = 5
    # Reduce-scatter followed by residual add, RMS norm and FP8 Blockwise quantization
    # assume block size is 128
    kRSResidualRMSNormFP8BlockWiseQuant = 6
    # Reduce-scatter followed by add, residual add, RMS norm and FP8 Blockwise quantization
    # assume block size is 128
    kRSAddResidualRMSNormFP8BlockWiseQuant = 7
    # Reduce-scatter followed by add (moe branch hidden_states for longcat-flash), residual add, RMS norm
    kRSAddResidualRMSNorm = 8


class QuantizationSFLayout:
    SWIZZLED_128x4 = 0
    SWIZZLED_8x4 = 1
    LINEAR = 2


BarrierFlagCount = 256
MAX_COMM_SIZE = 2147483647 & ~((1 << 21) - 1)


@functools.cache
def get_trtllm_reducescatter_module():
    module = gen_trtllm_comm_module().build_and_load()

    @register_custom_op(
        "flashinfer::trtllm_reducescatter_fusion",
        mutates_args=[
            "reducescatter_in",
            "world_size",
            "world_rank",
            "token_num",
            "hidden_dim",
            "workspace_ptrs",
            "launch_with_pdl",
            "use_oneshot",
            "trigger_completion_at_end",
            "fp32_acc",
            "pattern_code",
            "num_token_current_rank",
            "reducescatter_out",
            "add_in",
            "residual_in",
            "residual_out",
            "norm_out",
            "quant_out",
            "scale_out",
            "rms_gamma",
            "rms_eps",
            "scale_factor",
            "layout_code",
        ],
    )
    def trtllm_reducescatter_fusion(
        reducescatter_in: torch.Tensor,
        world_size: int,
        world_rank: int,
        token_num: int,
        hidden_dim: int,
        workspace_ptrs: torch.Tensor,
        launch_with_pdl: bool,
        use_oneshot: bool,
        trigger_completion_at_end: bool,
        fp32_acc: bool,
        pattern_code: ReduceScatterFusionPattern,
        num_token_current_rank: int,
        reducescatter_out: Optional[torch.Tensor],
        add_in: Optional[torch.Tensor],
        residual_in: Optional[torch.Tensor],
        residual_out: Optional[torch.Tensor],
        norm_out: Optional[torch.Tensor],
        quant_out: Optional[torch.Tensor],
        scale_out: Optional[torch.Tensor],
        rms_gamma: Optional[torch.Tensor],
        rms_eps: Optional[float],
        scale_factor: Optional[Union[torch.Tensor, float]],
        layout_code: Optional[QuantizationSFLayout],
    ) -> None:
        module.trtllm_reducescatter_fusion(
            reducescatter_in,
            world_size,
            world_rank,
            token_num,
            hidden_dim,
            workspace_ptrs,
            launch_with_pdl,
            use_oneshot,
            trigger_completion_at_end,
            fp32_acc,
            pattern_code,
            num_token_current_rank,
            reducescatter_out,
            add_in,
            residual_in,
            residual_out,
            norm_out,
            quant_out,
            scale_out,
            rms_gamma,
            rms_eps,
            scale_factor,
            layout_code,
        )

    return SimpleNamespace(
        trtllm_reducescatter_fusion=trtllm_reducescatter_fusion,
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
    return comm_size_mb <= _use_oneshot_heuristics[world_size]


def trtllm_create_ipc_workspace_for_reduce_scatter_fusion(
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
    - use_fp32_lamport: if True, we will use fp32 datatype in reduce-scatter fusion.
    - group: the process group to use.
    - create_metadata: if True, return metadata dict as third element (default: False).

    Returns:
    - If create_metadata=False: (ipc_handles, workspace_tensor)
    - If create_metadata=True: (ipc_handles, workspace_tensor, metadata)
      where metadata contains: tp_rank, tp_size, max_token_num, hidden_dim,
      use_fp32_lamport, buffer_size, flag_size, lamport_comm_size, lamport_buffer_size

    Note:
    We would init 3 IPC buffers for trtllm_reducescatter_fusion.
    They are sized as follows:
    [buffer_size, flag_size, lamport_buffer_size * 3]
    where:
    - buffer_size: tp_size * max_token_num * hidden_dim * sizeof(half)
    - flag_size: tp_size * BarrierFlagCount * sizeof(int)
    - lamport_buffer_size: tp_size * max_token_num * tp_size * hidden_dim * sizeof(half)
      where sizeof(elem) = 2 (fp16/bf16) or 4 (fp32 when use_fp32_lamport=True)
    The workspace is passed as workspace field in ReduceScatterFusionParams.

    We use tp_size and world_size here interchangeably (reducescatterFusion).

    Reference: trtllm, cpp/tensorrt_llm/kernels/communicationKernels/allReduceWorkspace.cu, Workspace init
    """

    buffer_size = tp_size * max_token_num * hidden_dim * 2
    flag_size = tp_size * BarrierFlagCount * 4
    # lamport_comm_size = tp_size * max(max_token_num, OneShotMaxToken) * hidden_dim * 2
    # enable larger workspace for cases > OneShotMaxToken
    lamport_comm_size = (
        tp_size * max_token_num * hidden_dim * 2
        if not use_fp32_lamport
        else tp_size * max_token_num * hidden_dim * 4
    )
    if lamport_comm_size > MAX_COMM_SIZE:
        logging.warning(
            f"warning: lamport_comm_size {lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}, set to MAX_COMM_SIZE"
        )
        lamport_comm_size = MAX_COMM_SIZE

    lamport_buffer_size = lamport_comm_size * 3

    # we should init 3 buffers for reduce-scatter fusion:
    # [buffer_size, flag_size, lamport_buffer_size]

    ipc_handles: List[List[int]] = list()
    for size in [buffer_size, flag_size, lamport_buffer_size]:
        # all sizes should be aligned to 1LU << 21 bytes (2MB)
        aligned_size = round_up(size, 1 << 21)
        ipc_handles.append(create_shared_buffer(aligned_size, group))

    print(
        f"rank {tp_rank} allocated ipc_handles: {[[hex(handle) for handle in sublist] for sublist in ipc_handles]}"
    )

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
    """
    NOTE:
    The flags are for the lamport communication states.
    atomic flag read counter: kernel_flag_ptr[0] = 0;
    non-lamport flag: kernel_flag_ptr[1] = 0;
    lamport flag: kernel_flag_ptr[2] = 0;
    lamport triple buffer offset: kernel_flag_ptr[3] = lamport_comm_size;
    lamport clear size: kernel_flag_ptr[4] = 0;
    """
    # malloc cuda memory of int32_t * 5
    flag_ptr = cudart.cudaMalloc(5 * 4)
    # initialize the flag to [0,0,0,lamport_comm_size,0]
    cudart.cudaMemset(flag_ptr, 0, 5 * 4)
    # Set flag_ptr[3] = lamport_comm_size
    lamport_comm_size_bytes = lamport_comm_size.to_bytes(4, byteorder="little")
    cudart.cudaMemcpy(
        c_void_p(flag_ptr.value + 3 * 4), cast(lamport_comm_size_bytes, c_void_p), 4
    )
    print("set flag_ptr[3] = lamport_comm_size: ", lamport_comm_size)
    # add flag_ptr to workspace
    workspace.append(flag_ptr.value)

    for i in range(len(workspace)):
        print(f"Rank {tp_rank} workspace[{i}] {hex(workspace[i])}")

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
            "lamport_buffer_size": lamport_buffer_size,
        }
        return ipc_handles, workspace_tensor, metadata
    else:
        return ipc_handles, workspace_tensor


def trtllm_destroy_ipc_workspace_for_reduce_scatter_fusion(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    """
    Parameters:
    - workspace: the workspace to destroy.
    - group: the process group to use.

    Note:
    This function is used to destroy a workspace for reduce-scatter fusion.
    The workspace is a list of IPC handles.
    The workspace should be destroyed after calling trtllm_reducescatter_fusion.
    The workspace can be reused for multiple reduce-scatter fusion calls under the same configuration.
    """

    for ipc_handle in workspace:
        free_shared_buffer(ipc_handle, group)


def trtllm_reducescatter_fusion(
    reducescatter_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    launch_with_pdl: bool,
    trigger_completion_at_end: bool,
    fp32_acc: bool,
    num_token_current_rank: int,
    pattern_code: ReduceScatterFusionPattern,
    use_oneshot: Optional[bool],
    reducescatter_out: Optional[torch.Tensor],
    add_in: Optional[torch.Tensor],
    residual_in: Optional[torch.Tensor],
    residual_out: Optional[torch.Tensor],
    norm_out: Optional[torch.Tensor],
    quant_out: Optional[torch.Tensor],
    scale_out: Optional[torch.Tensor],
    rms_gamma: Optional[torch.Tensor],
    rms_eps: Optional[float],
    scale_factor: Optional[Union[torch.Tensor, float]],
    layout_code: Optional[QuantizationSFLayout],
    metadata: Optional[dict] = None,
) -> None:
    """
    Reduce-scatter fusion kernel with optional residual add, RMS norm, and quantization.

    Parameters:
    - reducescatter_in: the input tensor. [token_num, hidden_dim]
    - world_size: the size of the process group.
    - world_rank: the rank of the current process.
    - token_num: the number of tokens in the sequence.
    - hidden_dim: the dimension of the hidden states.
    - workspace_ptrs: the workspace pointers.
    - launch_with_pdl: whether to launch with pdl.
    - use_oneshot: whether to use oneshot. If None, internal heuristics will be used.
    - trigger_completion_at_end: whether to trigger completion at the end.
    - fp32_acc: whether to use fp32 accumulation.
    - num_token_current_rank: output.shape(0) in this rank
    - pattern_code: the pattern code.
    - reducescatter_out: the output tensor. [num_token_current_rank, hidden_dim]
    - add_in: add operator input tensor. [num_token_current_rank, hidden_dim]
    - residual_in: the residual input tensor. [num_token_current_rank, hidden_dim]
    - residual_out: the residual output tensor. [num_token_current_rank, hidden_dim]
    - norm_out: the norm output tensor. [num_token_current_rank, hidden_dim]
    - quant_out: the quant output tensor. [num_token_current_rank, hidden_dim]
    - scale_out: the scale output tensor.
    - rms_gamma: the rms gamma tensor. [hidden_dim]
    - rms_eps: the rms epsilon value.
    - scale_factor: the scale factor. For cudaGraphs safety, it should be a tensor.
    - layout_code: the layout code.
    - metadata: optional workspace metadata dict.
    """

    if metadata is not None:
        errors = []
        required_keys = ["max_token_num", "tp_size", "hidden_dim", "use_fp32_lamport"]
        for key in required_keys:
            if key not in metadata:
                errors.append(f"Workspace metadata is missing required key: {key}")
        if errors:
            error_msg = "Workspace metadata validation failed:\n" + "\n".join(
                f"  - {e}" for e in errors
            )
            raise ValueError(error_msg)

        if token_num > metadata["max_token_num"]:
            errors.append(
                f"token_num ({token_num}) exceeds workspace max_token_num ({metadata['max_token_num']})."
            )

        if world_size != metadata["tp_size"]:
            errors.append(
                f"world_size ({world_size}) does not match workspace tp_size ({metadata['tp_size']})."
            )

        if hidden_dim != metadata["hidden_dim"]:
            errors.append(
                f"hidden_dim ({hidden_dim}) does not match workspace hidden_dim ({metadata['hidden_dim']})."
            )

        if metadata["use_fp32_lamport"] != (reducescatter_in.dtype == torch.float32):
            errors.append(
                f"use_fp32_lamport ({metadata['use_fp32_lamport']}) does not match reducescatter_in.dtype ({reducescatter_in.dtype})."
            )

        if errors:
            error_msg = "Workspace validation failed:\n" + "\n".join(
                f"  - {e}" for e in errors
            )
            raise ValueError(error_msg)

    if use_oneshot is None:
        use_oneshot = _should_use_oneshot(
            token_num, hidden_dim, reducescatter_in.dtype, world_size
        )

    if not use_oneshot:
        assert token_num > world_size, "sequence length should be larger than tp_size"
    
    if pattern_code == ReduceScatterFusionPattern.kRSResidualRMSNormFP8BlockWiseQuant:
        assert use_oneshot, "Currently not supported!"

    required_lamport_comm_size = (
        token_num * hidden_dim * 2 * world_size
        if reducescatter_in.dtype != torch.float32
        else token_num * hidden_dim * 4 * world_size
    )

    if required_lamport_comm_size > MAX_COMM_SIZE and use_oneshot:
        logging.warning(
            f"required_lamport_comm_size {required_lamport_comm_size} is greater than MAX_COMM_SIZE {MAX_COMM_SIZE}. Cannot use oneshot in this case."
        )
        use_oneshot = False

    if scale_factor is not None:
        if isinstance(scale_factor, torch.Tensor):
            scale_factor = scale_factor.to(torch.float32)
        else:
            scale_factor = torch.tensor(
                [scale_factor], dtype=torch.float32, device=reducescatter_in.device
            )

    get_trtllm_reducescatter_module().trtllm_reducescatter_fusion(
        reducescatter_in=reducescatter_in,
        world_size=world_size,
        world_rank=world_rank,
        token_num=token_num,
        hidden_dim=hidden_dim,
        workspace_ptrs=workspace_ptrs,
        launch_with_pdl=launch_with_pdl,
        use_oneshot=use_oneshot,
        trigger_completion_at_end=trigger_completion_at_end,
        fp32_acc=fp32_acc,
        pattern_code=pattern_code,
        num_token_current_rank=num_token_current_rank,
        reducescatter_out=reducescatter_out,
        add_in=add_in,
        residual_in=residual_in,
        residual_out=residual_out,
        norm_out=norm_out,
        quant_out=quant_out,
        scale_out=scale_out,
        rms_gamma=rms_gamma,
        rms_eps=rms_eps,
        scale_factor=scale_factor,
        layout_code=layout_code,
    )
