import itertools

import pytest
import torch

from flashinfer.moe import topk_softmax


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk",
    list(itertools.product([1, 16, 128, 512], [4, 16, 64, 256], [1, 2, 4])),
)
def test_topk_softmax(num_tokens, num_experts, topk):
    gating_output = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="cuda")
    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_softmax(topk_weights, topk_indices, gating_output)

    softmax_output = torch.softmax(gating_output, dim=-1)
    topk_weights_ref, topk_indices_ref = torch.topk(softmax_output, topk, dim=-1)

    torch.testing.assert_close(topk_weights, topk_weights_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(topk_indices, topk_indices_ref.to(torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk, dtype",
    list(
        itertools.product(
            [1, 16, 128, 512],
            [4, 16, 64, 256],
            [1, 2, 4],
            [torch.float16, torch.bfloat16, torch.float32],
        )
    ),
)
def test_topk_softmax_dtype_regression(num_tokens, num_experts, topk, dtype):
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_softmax(topk_weights, topk_indices, gating_output)

    topk_weights_ref = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices_ref = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
    topk_softmax(topk_weights_ref, topk_indices_ref, gating_output.float())

    torch.testing.assert_close(topk_weights, topk_weights_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(topk_indices, topk_indices_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk",
    list(itertools.product([1, 16, 128, 512], [4, 16, 64, 256], [1, 2, 4])),
)
def test_topk_softmax_renormalize(num_tokens, num_experts, topk):
    gating_output = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16, device="cuda")
    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_softmax(topk_weights, topk_indices, gating_output, renormalize=True)

    topk_weights_ref = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices_ref = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
    topk_softmax(topk_weights_ref, topk_indices_ref, gating_output)
    topk_weights_ref = topk_weights_ref / topk_weights_ref.sum(dim=-1, keepdim=True)

    torch.testing.assert_close(topk_weights, topk_weights_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(topk_indices, topk_indices_ref, rtol=0, atol=0)

