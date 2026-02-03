"""
FP8 quantization ops (JIT).

Ported from sgl_kernel:
- sgl_per_tensor_quant_fp8
- sgl_per_token_group_quant_fp8
- sgl_per_token_group_quant_int8
- sgl_per_token_quant_fp8
"""

import functools
from pathlib import Path

import torch

from .jit import env as jit_env
from .jit.sgl_fp8_quantization import gen_sgl_fp8_quantization_module


@functools.cache
def _get_sgl_fp8_quantization_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "sgl_fp8_quantization.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_sgl_fp8_quantization_module().build_and_load()


def sgl_per_tensor_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    is_static: bool,
) -> None:
    """
    Per-tensor FP8 quantization.
    - input: CUDA fp16/bf16/fp32
    - output_q: CUDA float8_e4m3fn
    - output_s: CUDA float32 (scale, typically a scalar/1-element tensor)
    - is_static: if False, compute absmax into output_s; if True, reuse output_s
    """
    _get_sgl_fp8_quantization_module().sgl_per_tensor_quant_fp8(
        input, output_q, output_s, is_static
    )


def sgl_per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    """
    Per-token FP8 quantization (one scale per token).
    - input: [num_tokens, hidden_dim] CUDA fp16/bf16/fp32
    - output_q: same shape CUDA float8_e4m3fn
    - output_s: [num_tokens] CUDA float32
    """
    _get_sgl_fp8_quantization_module().sgl_per_token_quant_fp8(input, output_q, output_s)


def sgl_per_token_group_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    fp8_min: float,
    fp8_max: float,
    scale_ue8m0: bool,
) -> None:
    """
    Per-token-group FP8 quantization (group_size elements share a scale).

    Notes (matching sgl_kernel behavior):
    - output_q can be int8 or float8_e4m3fn (kernel supports both).
    - output_s is expected to be 2D. If column-major and scale_ue8m0=True, output_s should be int32.
      Otherwise output_s should be float32.
    """
    _get_sgl_fp8_quantization_module().sgl_per_token_group_quant_fp8(
        input,
        output_q,
        output_s,
        group_size,
        eps,
        fp8_min,
        fp8_max,
        scale_ue8m0,
    )


def sgl_per_token_group_quant_int8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    int8_min: float,
    int8_max: float,
) -> None:
    """
    Per-token-group INT8 quantization (group_size elements share a scale).

    This is the sgl_kernel-compatible entry for int8 output.
    """
    _get_sgl_fp8_quantization_module().sgl_per_token_group_quant_int8(
        input,
        output_q,
        output_s,
        group_size,
        eps,
        int8_min,
        int8_max,
    )

