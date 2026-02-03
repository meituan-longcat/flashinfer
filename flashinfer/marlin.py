"""
Marlin helper ops (JIT).

Ported from sgl_kernel:
- gptq_marlin_repack
"""

import functools
from pathlib import Path

import torch

from .jit import env as jit_env
from .jit.marlin import gen_marlin_module


@functools.cache
def _get_marlin_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "gptq_marlin_repack.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_marlin_module().build_and_load()


def gptq_marlin_repack(
    b_q_weight: torch.Tensor,
    perm: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    """
    Equivalent to `sgl_kernel.gptq_marlin_repack`.

    - b_q_weight: int32 CUDA, shape [size_k / (32/num_bits), size_n]
    - perm: int32 CUDA, 1D; can be empty (numel==0) to indicate no act_order
    - returns: int32 CUDA, shape [size_k / 16, size_n * 16 / (32/num_bits)]
    """
    if num_bits not in (4, 8):
        raise ValueError("num_bits must be 4 or 8")
    pack_factor = 32 // int(num_bits)
    out = torch.empty(
        (int(size_k) // 16, int(size_n) * 16 // pack_factor),
        device=b_q_weight.device,
        dtype=torch.int32,
    )
    _get_marlin_module().gptq_marlin_repack(out, b_q_weight, perm, int(size_k), int(size_n), int(num_bits))
    return out

