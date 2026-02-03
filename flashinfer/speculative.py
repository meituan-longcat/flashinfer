"""
Speculative decoding helper ops (JIT).

Ported from sgl_kernel:
- ngram_matching
- resolve_future_tensors
"""

import functools
from pathlib import Path

import torch

from .jit import env as jit_env
from .jit.speculative import gen_speculative_module


@functools.cache
def _get_speculative_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "ngram_matching.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_speculative_module().build_and_load()


def ngram_matching(
    context_tokens: torch.Tensor,
    context_lens: torch.Tensor,
    verified_tokens: torch.Tensor,
    accept_lengths: torch.Tensor,
    draft_tokens_output: torch.Tensor,
    ngram_min_n: int,
    ngram_max_n: int,
    batch_size: int,
    draft_token_num: int,
    max_context_len: int,
) -> None:
    """
    Equivalent to `sgl_kernel.ngram_matching` (but does not take an explicit cuda_stream arg).

    Expected dtypes (matching sgl_kernel tests):
    - context_tokens: int32 CUDA, shape [>=batch_size, max_context_len]
    - context_lens: int32 CUDA, shape [>=batch_size]
    - verified_tokens: int32 CUDA, shape [>=batch_size * draft_token_num]
    - accept_lengths: int32 CUDA, shape [>=batch_size]
    - draft_tokens_output: int32 CUDA, shape [>=batch_size, draft_token_num-1] (mutated)
    """
    _get_speculative_module().ngram_matching(
        context_tokens,
        context_lens,
        verified_tokens,
        accept_lengths,
        draft_tokens_output,
        int(ngram_min_n),
        int(ngram_max_n),
        int(batch_size),
        int(draft_token_num),
        int(max_context_len),
    )


def resolve_future_tensors(
    input: torch.Tensor,
    future_map: torch.Tensor,
    output: torch.Tensor,
    indices: torch.Tensor,
    spec_steps: int,
) -> None:
    """
    Equivalent to `sgl_kernel.resolve_future_tensors` (but does not take an explicit cuda_stream arg).

    Semantics (from sgl_kernel):
    - input: [spec_steps, bs, ...]
    - future_map: [spec_steps, future_map_size, ...]
    - indices: [bs] int32; chooses which future entry to use per batch element
    - output: same shape/dtype as input (mutated)
    - if input element < 0: replace with future_map value; else copy input
    """
    _get_speculative_module().resolve_future_tensors(input, future_map, output, indices, int(spec_steps))

