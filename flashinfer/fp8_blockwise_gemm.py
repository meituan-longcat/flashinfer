"""
FP8 blockwise-scaled GEMM (ported from sgl_kernel).

JIT-only: this wrapper loads a CUDA/CUTLASS kernel at runtime.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from flashinfer.jit import env as jit_env
from flashinfer.jit.fp8_blockwise_gemm import gen_fp8_blockwise_gemm_module


def _pad_rows(
    tensor: torch.Tensor, alignment: int = 4, *, is_column_major: bool = False
) -> torch.Tensor:
    # Same behavior as sgl_kernel/include/utils.h::pad_tensor
    rows = tensor.size(0)
    cols = tensor.size(1)
    pad_rows = (alignment - (rows % alignment)) % alignment
    if pad_rows == 0:
        return tensor
    padding = torch.zeros((pad_rows, cols), device=tensor.device, dtype=tensor.dtype)
    tensor_padded = torch.cat([tensor, padding], dim=0)
    if is_column_major:
        return tensor_padded.t().contiguous().t()
    return tensor_padded


@torch.library.custom_op("flashinfer::fp8_blockwise_scaled_mm", mutates_args=())
def fp8_blockwise_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Equivalent to sgl_kernel.fp8_blockwise_scaled_mm.

    Requirements (same as sgl_kernel checks):
    - mat_a: [m, k], CUDA, float8_e4m3fn, row-major (stride(1)==1)
    - mat_b: [k, n], CUDA, float8_e4m3fn, column-major (stride(0)==1)
    - scales_a: [m, k/128], CUDA, float32
    - scales_b: [k/128, n/128], CUDA, float32
    - out_dtype: torch.float16 or torch.bfloat16
    """
    if out_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("out_dtype must be torch.float16 or torch.bfloat16")

    if mat_a.ndim != 2 or mat_b.ndim != 2:
        raise ValueError("mat_a and mat_b must be 2D tensors")
    if scales_a.ndim != 2 or scales_b.ndim != 2:
        raise ValueError("scales_a and scales_b must be 2D tensors")

    # Mirror sgl_kernel semantics: pad A/scales_a to 4 rows if needed.
    original_rows = mat_a.shape[0]
    mat_a_padded = _pad_rows(mat_a, alignment=4, is_column_major=False)
    scales_a_padded = _pad_rows(scales_a, alignment=4, is_column_major=True)

    out_padded = torch.empty(
        (mat_a_padded.shape[0], mat_b.shape[1]), device=mat_a.device, dtype=out_dtype
    )

    # Source checkout override (same pattern used by other migrated JIT wrappers)
    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / "csrc").is_dir() and (repo_root / "include").is_dir():
        os.environ.setdefault("FLASHINFER_CSRC_DIR", str(repo_root / "csrc"))
        os.environ.setdefault("FLASHINFER_INCLUDE_DIR", str(repo_root / "include"))

    module = gen_fp8_blockwise_gemm_module().build_and_load()
    module.fp8_blockwise_scaled_mm(
        out_padded,
        mat_a_padded,
        mat_b,
        scales_a_padded,
        scales_b,
    )

    return out_padded[:original_rows]


@torch.library.register_fake("flashinfer::fp8_blockwise_scaled_mm")
def _fake_fp8_blockwise_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    # Shape-only fake implementation for tracing.
    return torch.empty((mat_a.shape[0], mat_b.shape[1]), device=mat_a.device, dtype=out_dtype)

