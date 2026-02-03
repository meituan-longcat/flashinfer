from __future__ import annotations

from typing import Optional

import pytest
import torch

import flashinfer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_torch_impl(
    score: torch.Tensor,
    seq_len: int,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Ported from sgl_kernel/tests/test_topk.py
    assert score.dim() == 2
    if row_starts is None:
        return torch.topk(score[:, :seq_len], topk, dim=-1, sorted=False).indices
    ks = row_starts.cpu().tolist()
    ke = (row_starts + seq_len).tolist()
    scores = []
    for i, (start, end) in enumerate(zip(ks, ke)):
        scores.append(score[i, start:end].unsqueeze(0))
    score2 = torch.cat(scores, dim=0)
    return torch.topk(score2, topk, dim=-1, sorted=False).indices


def _ref_torch_transform_decode_impl(
    score: torch.Tensor,
    seq_len: int,
    src_page_table: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Ported from sgl_kernel/tests/test_topk.py
    batch_size, _ = score.shape
    assert score.shape[0] == src_page_table.shape[0]
    assert seq_len >= topk
    indices = _ref_torch_impl(score, seq_len, topk, row_starts=row_starts)
    topk_indices = torch.empty((batch_size, topk), dtype=torch.int32, device=score.device)
    for i in range(batch_size):
        topk_indices[i] = src_page_table[i, indices[i]]
    return topk_indices


def _assert_equal_allowing_ties(
    score: torch.Tensor,
    indices_ref: torch.Tensor,
    indices_our: torch.Tensor,
    bs: int,
    k: int,
    seq_len: int,
    max_permit_error: int = 0,
):
    # Ported from sgl_kernel/tests/test_topk.py
    indices_our_cpu = indices_our.cpu().tolist()
    indices_ref_cpu = indices_ref.cpu().tolist()

    wrong_values = 0
    for i in range(bs):
        indices_ref_set_i = set(indices_ref_cpu[i])
        indices_our_set_i = set(indices_our_cpu[i])
        more = indices_our_set_i - indices_ref_set_i
        less = indices_ref_set_i - indices_our_set_i
        if len(more) > 0 or len(less) > 0:
            more_values = sorted(score[i, idx].item() for idx in more)
            less_values = sorted(score[i, idx].item() for idx in less)
            if more_values != less_values:
                wrong_values += len(more)
        assert wrong_values <= max_permit_error, f"{wrong_values=}, {max_permit_error=}"


MAX_SEQ_LEN = 131072  # match sgl_kernel fast_topk kernel assumption


@pytest.mark.parametrize("bs", [1, 16, 128])
@pytest.mark.parametrize("k", [2048])  # only support 2048
@pytest.mark.parametrize("seq_len", [2048, 4096, 16384])
@pytest.mark.parametrize("has_row_starts", [True, False])
@torch.inference_mode()
def test_fast_topk_v2_matches_reference(bs: int, k: int, seq_len: int, has_row_starts: bool) -> None:
    torch.manual_seed(42)
    score = torch.randn(bs, MAX_SEQ_LEN, dtype=torch.float32, device="cuda")
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="cuda")
    row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="cuda") if has_row_starts else None

    indices_ref = _ref_torch_impl(score, seq_len, k, row_starts=row_starts)
    indices_our = flashinfer.fast_topk_v2(score, lengths, k, row_starts=row_starts)

    indices_ref = torch.sort(indices_ref, dim=-1).values
    indices_our = torch.sort(indices_our, dim=-1).values

    # sgl_kernel test allows a few mismatches due to ties; keep same spirit here.
    _assert_equal_allowing_ties(score, indices_ref, indices_our, bs, k, seq_len, max_permit_error=5)


@pytest.mark.parametrize("bs", [1, 16, 128])
@pytest.mark.parametrize("k", [2048])  # only support 2048
@pytest.mark.parametrize("seq_len", [2048, 4096, 16384])
@pytest.mark.parametrize("mode", ["extend", "decode"])
@torch.inference_mode()
def test_fast_topk_transform_fused_matches_reference(bs: int, k: int, seq_len: int, mode: str) -> None:
    # Ported from sgl_kernel/tests/test_topk.py (reduced parameter ranges).
    torch.manual_seed(42)

    if mode == "decode":
        step = 1
    else:
        step = 4 if bs % 4 == 0 else 1
    num_tokens = bs
    bs2 = bs // step

    row_starts = torch.randint(0, 2048, (bs2,), dtype=torch.int32, device="cuda") if mode == "extend" else None

    score = torch.randn(bs2, MAX_SEQ_LEN, dtype=torch.float32, device="cuda")
    lengths = torch.full((bs2,), seq_len, dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.arange(0, num_tokens + 1, step=step, dtype=torch.int32, device="cuda")

    # page table is arange, so mapping is identity (matches sgl_kernel test).
    src_page_table = torch.arange(0, seq_len, dtype=torch.int32, device="cuda").unsqueeze(0).expand(bs2, -1)

    dst_ref = _ref_torch_transform_decode_impl(score, seq_len, src_page_table, k, row_starts=row_starts)
    dst_our = flashinfer.fast_topk_transform_fused(
        score=score,
        lengths=lengths,
        page_table_size_1=src_page_table,
        cu_seqlens_q=cu_seqlens_q,
        topk=k,
        row_starts=row_starts,
    )

    dst_ref = torch.sort(dst_ref, dim=-1).values
    dst_our = torch.sort(dst_our, dim=-1).values
    _assert_equal_allowing_ties(score, dst_ref, dst_our, bs2, k, seq_len, max_permit_error=5)

