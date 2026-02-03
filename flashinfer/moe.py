"""
MoE helper ops (JIT).

Ported from sgl_kernel:
- moe_align_block_size
- topk_softmax
- moe_fused_gate
"""

import functools
from pathlib import Path

import torch

from .jit import env as jit_env
from .jit.moe_align import gen_moe_align_module
from .jit.moe_ops import gen_moe_ops_module


@functools.cache
def _get_moe_align_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "moe_align_block_size.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_moe_align_module().build_and_load()


@functools.cache
def _get_moe_ops_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "moe_topk_softmax.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_moe_ops_module().build_and_load()


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor,
    pad_sorted_token_ids: bool = False,
) -> None:
    """
    Align MoE routing results to `block_size` per expert.

    This is a low-level in-place op. Semantics match sgl_kernel:
    - **Inputs**: `topk_ids` (1D int32/int64, CUDA) with values in [-1, num_experts-1]
      or [0, num_experts-1] depending on caller convention.
    - **Outputs (mutated)**:
      - `sorted_token_ids` (int32): indices into `topk_ids` after sorting/grouping by expert
      - `experts_ids` (int32): expert id per block
      - `num_tokens_post_pad` (int32, shape [1]): total tokens after padding to blocks
      - `cumsum_buffer` (int32, shape [num_experts+1]): scratch/prefix sums (mutated)
    """
    _get_moe_align_module().moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
) -> None:
    """
    sgl_kernel-compatible `topk_softmax`.

    - **Inputs**: `gating_output` is [num_tokens, num_experts] float16/bf16/fp32 (CUDA)
    - **Outputs (mutated)**:
      - `topk_weights` is [num_tokens, topk] float32 (CUDA)
      - `topk_indices` is [num_tokens, topk] int32 (CUDA)
    """
    _get_moe_ops_module().topk_softmax(topk_weights, topk_indices, gating_output, renormalize)


def moe_fused_gate(
    input_tensor: torch.Tensor,
    bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: float = 0.0,
    apply_routed_scaling_factor_on_output: bool = False,
):
    """
    sgl_kernel-compatible `moe_fused_gate`.

    Returns `(output, indices)`:
    - `output`: [num_tokens, topk] float32
    - `indices`: [num_tokens, topk] int32
    """
    if input_tensor.dim() != 2:
        raise ValueError("input_tensor must be 2D [num_tokens, num_experts]")
    num_tokens = input_tensor.shape[0]
    out = torch.empty((num_tokens, topk), device=input_tensor.device, dtype=torch.float32)
    idx = torch.empty((num_tokens, topk), device=input_tensor.device, dtype=torch.int32)
    _get_moe_ops_module().moe_fused_gate(
        input_tensor,
        bias,
        int(num_expert_group),
        int(topk_group),
        int(topk),
        int(num_fused_shared_experts),
        float(routed_scaling_factor),
        bool(apply_routed_scaling_factor_on_output),
        out,
        idx,
    )
    return out, idx

