"""
INT8 scaled MM (JIT).

Ported from sgl_kernel: int8_scaled_mm (rowwise scales + optional bias).
"""

import functools
from pathlib import Path
from typing import Optional

import torch

from .jit import env as jit_env
from .jit.int8_scaled_mm import gen_int8_scaled_mm_module


@functools.cache
def _get_int8_scaled_mm_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "int8_scaled_mm.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_int8_scaled_mm_module().build_and_load()


def int8_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Equivalent to sgl_kernel.int8_scaled_mm.

    - mat_a: [m, k] CUDA int8, row-major (stride(1)==1), k%16==0
    - mat_b: [k, n] CUDA int8, column-major (stride(0)==1), k%16==0, n%8==0
    - scales_a: [m] CUDA float32 contiguous
    - scales_b: [n] CUDA float32 contiguous
    - out_dtype: torch.float16 or torch.bfloat16
    - bias: optional [n] CUDA tensor, contiguous, dtype==out_dtype
    """
    if out_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("out_dtype must be torch.float16 or torch.bfloat16")
    out = torch.empty((mat_a.shape[0], mat_b.shape[1]), device=mat_a.device, dtype=out_dtype)
    _get_int8_scaled_mm_module().int8_scaled_mm(out, mat_a, mat_b, scales_a, scales_b, bias)
    return out

