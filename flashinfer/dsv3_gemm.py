"""
DeepSeek-V3 min-latency GEMM kernels (JIT).

Ported from sgl_kernel:
- dsv3_router_gemm
- dsv3_fused_a_gemm
"""

import functools
from pathlib import Path
from typing import Optional

import torch

from .jit import env as jit_env
from .jit.dsv3_gemm import gen_dsv3_gemm_module


@functools.cache
def _get_dsv3_gemm_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "dsv3_router_gemm.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_dsv3_gemm_module().build_and_load()


def dsv3_fused_a_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Equivalent to `sgl_kernel.dsv3_fused_a_gemm`.

    Constraints (matching the kernel):
    - mat_a: bf16 CUDA [num_tokens, hd_in], row-major (stride(-1)==1), 1<=num_tokens<=16
    - mat_b: bf16 CUDA [hd_in, hd_out], column-major (stride(0)==1) (often from transpose)
    - output: bf16 CUDA [num_tokens, hd_out], row-major
    """
    if output is None:
        output = torch.empty((mat_a.shape[0], mat_b.shape[1]), device=mat_a.device, dtype=mat_a.dtype)
    _get_dsv3_gemm_module().dsv3_fused_a_gemm(output, mat_a, mat_b)
    return output


def dsv3_router_gemm(
    hidden_states: torch.Tensor,
    router_weights: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Equivalent to `sgl_kernel.dsv3_router_gemm`.

    Notes (matching sgl_kernel kernel behavior):
    - hidden_states: bf16 CUDA [num_tokens, hidden_dim]
    - router_weights: bf16 or fp32 CUDA [num_experts, hidden_dim]
    - output is **float32** (the underlying kernel enforces this)
    """
    if out_dtype is not torch.float32:
        raise ValueError("dsv3_router_gemm only supports out_dtype=torch.float32 (matches sgl_kernel kernel).")
    output = torch.empty(
        (hidden_states.shape[0], router_weights.shape[0]),
        device=hidden_states.device,
        dtype=torch.float32,
    )
    _get_dsv3_gemm_module().dsv3_router_gemm(output, hidden_states, router_weights)
    return output

