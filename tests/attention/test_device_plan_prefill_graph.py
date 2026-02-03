import pytest
import torch

import flashinfer
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper


@pytest.mark.parametrize("bs", [1, 2, 3, 8, 17])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("num_qo_heads", [4, 8, 16])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("max_num_pages", [1024])
def test_run_device_plan_prefill_graph_matches_wrapper_plan(
    bs: int, num_kv_heads: int, num_qo_heads: int, head_dim: int, max_num_pages: int
):
    """Ported from `sgl_kernel/tests/test_device_plan.py`.

    The wrapper's `.begin_forward/.plan` produces a golden `_int_workspace_buffer`.
    `flashinfer.run_device_plan_prefill_graph` should write identical contents into
    a fresh copy given the same `plan_info/qo_indptr/kv_indptr` inputs.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if num_qo_heads % num_kv_heads != 0:
        pytest.skip("GQA group size must be integer")

    device = "cuda"

    # Each request has fixed qo_len=2 tokens (same as sgl_kernel test).
    qo_indptr = torch.tensor([i * 2 for i in range(bs + 1)], device=device, dtype=torch.int32)

    # Make a valid monotonic kv_indptr with kv_indptr[0]=0 and kv_indptr[-1]=max_num_pages.
    # This models page-table indptr (same construction as sgl_kernel test).
    random_points = torch.sort(
        torch.cat(
            [
                torch.tensor([0], device=device),
                torch.randint(1, max_num_pages, (max(bs - 1, 0),), device=device),
                torch.tensor([max_num_pages], device=device),
            ]
        )
    )[0]
    kv_indptr = random_points.to(torch.int32)

    paged_kv_last_page_len = torch.ones((bs,), dtype=torch.int32, device=device)
    paged_kv_indices = torch.arange(max_num_pages, dtype=torch.int32, device=device)

    # Buffers required by CUDA-graph mode (fixed batch size).
    kv_indptr_buf = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
    cuda_graph_qo_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
    cuda_graph_kv_indices = torch.zeros((max_num_pages,), dtype=torch.int32, device=device)

    float_workspace_buffer = torch.zeros((512 * 1024 * 1024,), dtype=torch.uint8, device=device)

    prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
        float_workspace_buffer,
        "NHD",
        use_cuda_graph=True,
        backend="fa2",
        qo_indptr_buf=cuda_graph_qo_indptr,
        paged_kv_indptr_buf=kv_indptr_buf,
        paged_kv_indices_buf=cuda_graph_kv_indices,
        paged_kv_last_page_len_buf=paged_kv_last_page_len,
        custom_mask_buf=None,
        mask_indptr_buf=None,
    )

    test_int_workspace_buffer = prefill_wrapper._int_workspace_buffer.clone()

    # Plan writes into prefill_wrapper._int_workspace_buffer internally.
    prefill_wrapper.begin_forward(
        qo_indptr,
        kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        1,  # page_size (use 1 to match sgl_kernel test)
    )

    # FlashInfer (TVM-FFI) may represent plan_info as an ffi.Array (not a torch.Tensor).
    # The device_plan entrypoint expects a CPU torch.Tensor (DLTensor) of length 15 (int32/int64),
    # matching the C++ CHECK_CPU(plan_info) contract.
    plan_info = prefill_wrapper._plan_info
    if not torch.is_tensor(plan_info):
        plan_info = torch.tensor(list(plan_info), dtype=torch.int32, device="cpu")

    flashinfer.run_device_plan_prefill_graph(
        plan_info,
        test_int_workspace_buffer,
        qo_indptr,
        kv_indptr,
        bs,
        num_kv_heads,
        num_qo_heads // num_kv_heads,
    )

    # Compare sparse diff for a compact signal (same as sgl_kernel test).
    indices = torch.nonzero(prefill_wrapper._int_workspace_buffer).view(-1)
    indices_test = torch.nonzero(test_int_workspace_buffer).view(-1)

    assert torch.equal(indices, indices_test), (
        f"{bs=} {num_kv_heads=} {num_qo_heads=} {head_dim=} {max_num_pages=}\n"
        f"plan_info={prefill_wrapper._plan_info}\n"
        f"golden_indices={indices}\n"
        f"test_indices={indices_test}\n"
    )
    assert torch.equal(
        prefill_wrapper._int_workspace_buffer[indices], test_int_workspace_buffer[indices_test]
    ), (
        f"{bs=} {num_kv_heads=} {num_qo_heads=} {head_dim=} {max_num_pages=}\n"
        f"plan_info={prefill_wrapper._plan_info}\n"
        f"golden_values={prefill_wrapper._int_workspace_buffer[indices]}\n"
        f"test_values={test_int_workspace_buffer[indices_test]}\n"
    )

