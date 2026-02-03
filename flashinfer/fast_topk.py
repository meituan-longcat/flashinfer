"""
DeepSeek v3.2 optimized topk APIs (ported from sgl_kernel).

Exports:
- fast_topk_v2
- fast_topk_transform_fused
"""

import functools
from pathlib import Path
from typing import Optional

import torch

from .jit import env as jit_env
from .jit.fast_topk import gen_fast_topk_module


@functools.cache
def _get_fast_topk_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "fast_topk_ds_v32.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_fast_topk_module().build_and_load()


def fast_topk_v2(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Port of sgl_kernel.fast_topk_v2 (optimized for topk=2048).
    Returns int32 indices of shape (B, topk).
    """
    if topk != 2048:
        raise ValueError("fast_topk_v2 is only optimized for topk=2048")
    if score.ndim != 2:
        raise ValueError("score must be 2D (B, L)")
    if score.dtype != torch.float32:
        raise ValueError("score must be float32")
    if lengths.dtype != torch.int32:
        raise ValueError("lengths must be int32")
    if row_starts is not None and row_starts.dtype != torch.int32:
        raise ValueError("row_starts must be int32 if provided")

    out = torch.empty((score.size(0), topk), device=score.device, dtype=torch.int32)
    mod = _get_fast_topk_module()
    if row_starts is None:
        mod.fast_topk_no_row_starts(score, out, lengths)
    else:
        mod.fast_topk(score, out, lengths, row_starts)
    return out


def fast_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    page_table_size_1: torch.Tensor,  # page_size should be 1
    cu_seqlens_q: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Port of sgl_kernel.fast_topk_transform_fused (optimized for topk=2048).
    Returns int32 dst_page_table of shape (B, topk).
    """
    if topk != 2048:
        raise ValueError("fast_topk_transform_fused is only optimized for topk=2048")
    if score.ndim != 2:
        raise ValueError("score must be 2D (B, L)")
    if score.dtype != torch.float32:
        raise ValueError("score must be float32")
    if lengths.dtype != torch.int32:
        raise ValueError("lengths must be int32")
    if page_table_size_1.dtype != torch.int32:
        raise ValueError("page_table_size_1 must be int32")
    if cu_seqlens_q.dtype != torch.int32:
        raise ValueError("cu_seqlens_q must be int32")
    if row_starts is not None and row_starts.dtype != torch.int32:
        raise ValueError("row_starts must be int32 if provided")

    dst_page_table = torch.empty((score.size(0), topk), device=score.device, dtype=torch.int32)
    mod = _get_fast_topk_module()
    if row_starts is None:
        mod.fast_topk_transform_fused_no_row_starts(
            score,
            lengths,
            dst_page_table,
            page_table_size_1,
            cu_seqlens_q,
        )
    else:
        mod.fast_topk_transform_fused(
            score,
            lengths,
            dst_page_table,
            page_table_size_1,
            cu_seqlens_q,
            row_starts,
        )
    return dst_page_table

