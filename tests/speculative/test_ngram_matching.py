import pytest
import torch

from flashinfer.speculative import ngram_matching


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_ngram_matching_basic():
    batch_size = 2
    max_context_len = 20
    draft_token_num = 5
    ngram_min_n = 2
    ngram_max_n = 4

    context_tokens = torch.zeros((batch_size, max_context_len), dtype=torch.int32, device="cuda")
    context_tokens[0, :9] = torch.tensor([1, 2, 3, 4, 5, 6, 1, 2, 3], dtype=torch.int32, device="cuda")
    context_tokens[1, :7] = torch.tensor([10, 11, 12, 13, 14, 10, 11], dtype=torch.int32, device="cuda")
    context_lens = torch.tensor([9, 7], dtype=torch.int32, device="cuda")

    verified_tokens = torch.zeros((batch_size * draft_token_num,), dtype=torch.int32, device="cuda")
    accept_lengths = torch.tensor([0, 0], dtype=torch.int32, device="cuda")

    draft_tokens_output = torch.zeros((batch_size, draft_token_num - 1), dtype=torch.int32, device="cuda")

    ngram_matching(
        context_tokens=context_tokens,
        context_lens=context_lens,
        verified_tokens=verified_tokens,
        accept_lengths=accept_lengths,
        draft_tokens_output=draft_tokens_output,
        ngram_min_n=ngram_min_n,
        ngram_max_n=ngram_max_n,
        batch_size=batch_size,
        draft_token_num=draft_token_num,
        max_context_len=max_context_len,
    )

    result = draft_tokens_output.cpu().numpy()
    assert result[0, 0] == 4
    assert result[0, 1] == 5
    assert result[0, 2] == 6
    assert result[0, 3] == 1

    assert result[1, 0] == 12
    assert result[1, 1] == 13
    assert result[1, 2] == 14
    assert result[1, 3] == 10


def test_ngram_matching_with_verified_tokens():
    batch_size = 1
    max_context_len = 20
    draft_token_num = 6
    ngram_min_n = 2
    ngram_max_n = 5

    context_tokens = torch.zeros((batch_size, max_context_len), dtype=torch.int32, device="cuda")
    context_tokens[0, :5] = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device="cuda")
    context_lens = torch.tensor([5], dtype=torch.int32, device="cuda")

    verified_tokens = torch.zeros((batch_size * draft_token_num,), dtype=torch.int32, device="cuda")
    verified_tokens[:2] = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    accept_lengths = torch.tensor([2], dtype=torch.int32, device="cuda")

    draft_tokens_output = torch.zeros((batch_size, draft_token_num - 1), dtype=torch.int32, device="cuda")

    ngram_matching(
        context_tokens=context_tokens,
        context_lens=context_lens,
        verified_tokens=verified_tokens,
        accept_lengths=accept_lengths,
        draft_tokens_output=draft_tokens_output,
        ngram_min_n=ngram_min_n,
        ngram_max_n=ngram_max_n,
        batch_size=batch_size,
        draft_token_num=draft_token_num,
        max_context_len=max_context_len,
    )

    result = draft_tokens_output.cpu().numpy()
    assert result[0, 0] == 3
    assert result[0, 1] == 4
    assert result[0, 2] == 5
    assert result[0, 3] == 1
    assert result[0, 4] == 2


def test_ngram_matching_no_match():
    batch_size = 1
    max_context_len = 20
    draft_token_num = 5
    ngram_min_n = 3
    ngram_max_n = 5

    context_tokens = torch.zeros((batch_size, max_context_len), dtype=torch.int32, device="cuda")
    context_tokens[0, :8] = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32, device="cuda")
    context_lens = torch.tensor([8], dtype=torch.int32, device="cuda")

    verified_tokens = torch.zeros((batch_size * draft_token_num,), dtype=torch.int32, device="cuda")
    accept_lengths = torch.tensor([0], dtype=torch.int32, device="cuda")
    draft_tokens_output = torch.zeros((batch_size, draft_token_num - 1), dtype=torch.int32, device="cuda")

    ngram_matching(
        context_tokens=context_tokens,
        context_lens=context_lens,
        verified_tokens=verified_tokens,
        accept_lengths=accept_lengths,
        draft_tokens_output=draft_tokens_output,
        ngram_min_n=ngram_min_n,
        ngram_max_n=ngram_max_n,
        batch_size=batch_size,
        draft_token_num=draft_token_num,
        max_context_len=max_context_len,
    )

    result = draft_tokens_output.cpu().numpy()
    assert (result == 0).all()


def test_ngram_matching_leftmost_match():
    batch_size = 1
    max_context_len = 20
    draft_token_num = 11
    ngram_min_n = 2
    ngram_max_n = 2

    context_tokens = torch.zeros((batch_size, max_context_len), dtype=torch.int32, device="cuda")
    context_tokens[0, :12] = torch.tensor(
        [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2], dtype=torch.int32, device="cuda"
    )
    context_lens = torch.tensor([12], dtype=torch.int32, device="cuda")

    verified_tokens = torch.zeros((batch_size * draft_token_num,), dtype=torch.int32, device="cuda")
    accept_lengths = torch.tensor([0], dtype=torch.int32, device="cuda")
    draft_tokens_output = torch.zeros((batch_size, draft_token_num - 1), dtype=torch.int32, device="cuda")

    ngram_matching(
        context_tokens=context_tokens,
        context_lens=context_lens,
        verified_tokens=verified_tokens,
        accept_lengths=accept_lengths,
        draft_tokens_output=draft_tokens_output,
        ngram_min_n=ngram_min_n,
        ngram_max_n=ngram_max_n,
        batch_size=batch_size,
        draft_token_num=draft_token_num,
        max_context_len=max_context_len,
    )

    result = draft_tokens_output.cpu().numpy()
    expected = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
    for i, ev in enumerate(expected):
        assert result[0, i] == ev

