"""
Embedding scaling ops (JIT).

Ported from sgl_kernel:
- compute_n_gram_ids_v2
- update_token_table
"""

import functools
from pathlib import Path

import torch

from .jit import env as jit_env
from .jit.embedding_scaling import gen_embedding_scaling_module


@functools.cache
def _get_embedding_scaling_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "embedding_scaling.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_embedding_scaling_module().build_and_load()


def compute_n_gram_ids_v2(
    oe_n: int,
    oe_k: int,
    oe_weights: torch.Tensor,
    oe_mods: torch.Tensor,
    exclusive_oe_embeder_size_sums: torch.Tensor,
    tokens: torch.Tensor,
    exclusive_req_len_sums: torch.Tensor,
    oe_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    n_gram_ids: torch.Tensor,
) -> None:
    """
    In-place compute n-gram ids (v2) into `n_gram_ids`.

    This is a low-level op ported from sgl_kernel. All tensors are expected on CUDA.
    See the sglang implementation for semantic details.
    """
    _get_embedding_scaling_module().compute_n_gram_ids_v2(
        oe_n,
        oe_k,
        oe_weights,
        oe_mods,
        exclusive_oe_embeder_size_sums,
        tokens,
        exclusive_req_len_sums,
        oe_token_table,
        row_indices,
        column_starts,
        n_gram_ids,
    )


def update_token_table(
    tokens: torch.Tensor,
    oe_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    req_lens: torch.Tensor,
    ignore_tokens: torch.Tensor | None,
) -> None:
    """
    In-place update `oe_token_table` with `tokens`.

    Note: `ignore_tokens` should be a CUDA int32 1D tensor. If you have no ignore tokens,
    pass an empty tensor `torch.empty((0,), device="cuda", dtype=torch.int32)`.
    """
    if ignore_tokens is None:
        # TVM-FFI signature requires a DLTensor*. Mirror sgl_kernel semantics:
        # allow "no ignore tokens" by passing an empty CUDA int32 tensor.
        ignore_tokens = torch.empty((0,), device=tokens.device, dtype=torch.int32)

    _get_embedding_scaling_module().update_token_table(
        tokens,
        oe_token_table,
        row_indices,
        column_starts,
        req_lens,
        ignore_tokens,
    )

