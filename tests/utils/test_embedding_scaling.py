import pytest
import torch

from flashinfer.embedding_scaling import compute_n_gram_ids_v2, update_token_table


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _build_oe_params(oe_n: int, oe_k: int, base: int = 100):
    # Deterministic small OE params suitable for unit tests.
    # oe_mods: [oe_n-1, oe_k]
    mods = torch.tensor(
        [
            [97, 101],
            [103, 107],
            [109, 113],
        ][: oe_n - 1],
        device="cuda",
        dtype=torch.int32,
    )
    assert mods.shape == (oe_n - 1, oe_k)

    # oe_weights: [oe_n-1, oe_k, oe_n]
    weights = torch.empty((oe_n - 1, oe_k, oe_n), device="cuda", dtype=torch.int32)
    for n_idx in range(oe_n - 1):
        for k in range(oe_k):
            m = int(mods[n_idx, k].item())
            for j in range(oe_n):
                weights[n_idx, k, j] = pow(base, j, m)
    return weights, mods


def _ref_compute_n_gram_ids_v2(
    oe_n: int,
    oe_k: int,
    oe_weights: torch.Tensor,
    oe_mods: torch.Tensor,
    exclusive_oe_embeder_size_sums: torch.Tensor,
    oe_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    exclusive_req_len_sums: torch.Tensor,
):
    # Pure-python reference that matches `csrc/embedding_scaling.cu`:
    # n_gram_ids[i, n*oe_k+k] where n is (real_n-2) in [0, oe_n-2].
    batch_size = int(exclusive_req_len_sums.numel() - 1)
    max_context_len = int(oe_token_table.shape[1])
    out = torch.zeros(
        (int(exclusive_req_len_sums[-1].item()), (oe_n - 1) * oe_k),
        dtype=torch.int32,
        device="cpu",
    )

    oe_token_table_cpu = oe_token_table.cpu()
    row_indices_cpu = row_indices.cpu()
    column_starts_cpu = column_starts.cpu()
    excl_req_cpu = exclusive_req_len_sums.cpu()
    excl_sums_cpu = exclusive_oe_embeder_size_sums.cpu()
    oe_weights_cpu = oe_weights.cpu()
    oe_mods_cpu = oe_mods.cpu()

    for req_id in range(batch_size):
        req_start = int(excl_req_cpu[req_id].item())
        req_end = int(excl_req_cpu[req_id + 1].item())
        base_row = int(row_indices_cpu[req_id].item())
        req_token_table_index = base_row * max_context_len
        col0 = int(column_starts_cpu[req_id].item())
        for i in range(req_start, req_end):
            current_token_offset = i - req_start
            current_token_table_index = req_token_table_index + col0 + current_token_offset
            for n_idx in range(oe_n - 1):
                for k in range(oe_k):
                    oe_mod = int(oe_mods_cpu[n_idx, k].item())
                    n_gram_id = 0
                    for j in range(n_idx + 2):
                        if current_token_table_index - j < req_token_table_index:
                            break
                        table_token = int(
                            oe_token_table_cpu.view(-1)[current_token_table_index - j].item()
                        )
                        if table_token < 0:
                            break
                        w = int(oe_weights_cpu[n_idx, k, j].item())
                        n_gram_id += (table_token * w) % oe_mod
                    n_gram_id %= oe_mod
                    n_gram_id += int(excl_sums_cpu[n_idx * oe_k + k].item())
                    out[i, n_idx * oe_k + k] = int(n_gram_id)
    return out


def test_update_token_table_accepts_ignore_tokens_none():
    # Regression: flashinfer wrapper should accept ignore_tokens=None (sgl_kernel behavior).
    batch_size = 2
    max_context_len = 8
    req_lens = torch.tensor([4, 3], device="cuda", dtype=torch.int32)
    tokens = torch.tensor([1, 2, 3, 4, 10, 11, 12], device="cuda", dtype=torch.int32)

    oe_token_table_a = torch.full((2, max_context_len), -1, device="cuda", dtype=torch.int32)
    oe_token_table_b = torch.full((2, max_context_len), -1, device="cuda", dtype=torch.int32)
    row_indices = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    column_starts = torch.tensor([0, 1], device="cuda", dtype=torch.int32)

    update_token_table(tokens, oe_token_table_a, row_indices, column_starts, req_lens, ignore_tokens=None)
    update_token_table(
        tokens,
        oe_token_table_b,
        row_indices,
        column_starts,
        req_lens,
        ignore_tokens=torch.empty((0,), device="cuda", dtype=torch.int32),
    )

    torch.testing.assert_close(oe_token_table_a, oe_token_table_b)


def test_compute_n_gram_ids_v2_matches_reference_and_allows_padded_exclusive_sums():
    # Regression: exclusive_oe_embeder_size_sums can be longer than (oe_n-1)*oe_k.
    oe_n = 4
    oe_k = 2
    oe_weights, oe_mods = _build_oe_params(oe_n, oe_k, base=100)

    # Length is 7 while required is (oe_n-1)*oe_k = 6
    exclusive_oe_embeder_size_sums = torch.tensor(
        [0, 1000, 2000, 3000, 4000, 5000, 9999], device="cuda", dtype=torch.int32
    )

    batch_size = 2
    max_context_len = 8
    req_lens = torch.tensor([4, 3], device="cuda", dtype=torch.int32)
    tokens = torch.tensor([1, 2, 3, 4, 10, 11, 12], device="cuda", dtype=torch.int32)

    # prefix sums over flattened tokens
    exclusive_req_len_sums = torch.tensor([0, 4, 7], device="cuda", dtype=torch.int32)

    oe_token_table = torch.full((2, max_context_len), -1, device="cuda", dtype=torch.int32)
    row_indices = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    column_starts = torch.tensor([0, 1], device="cuda", dtype=torch.int32)

    # Fill token table (ignore_tokens=None should work)
    update_token_table(tokens, oe_token_table, row_indices, column_starts, req_lens, ignore_tokens=None)

    n_gram_ids = torch.empty((int(exclusive_req_len_sums[-1].item()), (oe_n - 1) * oe_k), device="cuda", dtype=torch.int32)
    compute_n_gram_ids_v2(
        oe_n=oe_n,
        oe_k=oe_k,
        oe_weights=oe_weights,
        oe_mods=oe_mods,
        exclusive_oe_embeder_size_sums=exclusive_oe_embeder_size_sums,
        tokens=tokens,
        exclusive_req_len_sums=exclusive_req_len_sums,
        oe_token_table=oe_token_table,
        row_indices=row_indices,
        column_starts=column_starts,
        n_gram_ids=n_gram_ids,
    )

    ref = _ref_compute_n_gram_ids_v2(
        oe_n=oe_n,
        oe_k=oe_k,
        oe_weights=oe_weights,
        oe_mods=oe_mods,
        exclusive_oe_embeder_size_sums=exclusive_oe_embeder_size_sums,
        oe_token_table=oe_token_table,
        row_indices=row_indices,
        column_starts=column_starts,
        exclusive_req_len_sums=exclusive_req_len_sums,
    )

    torch.testing.assert_close(n_gram_ids.cpu(), ref)

