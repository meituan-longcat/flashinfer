from __future__ import annotations

import pytest
import torch

import flashinfer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _merge_state_torch(
    v_a: torch.Tensor,  # [T, H, D]
    s_a: torch.Tensor,  # [T, H]
    v_b: torch.Tensor,  # [T, H, D]
    s_b: torch.Tensor,  # [T, H]
):
    # Ported (simplified) from sgl_kernel/tests/test_merge_state_v2.py
    s_a = s_a.clone()
    s_b = s_b.clone()
    s_a[s_a == torch.inf] = -torch.inf
    s_b[s_b == torch.inf] = -torch.inf

    max_lse = torch.maximum(s_a, s_b)
    a = torch.exp(s_a - max_lse)
    b = torch.exp(s_b - max_lse)
    se = a + b
    out_lse = torch.log(se) + max_lse

    a = (a / se).unsqueeze(-1)
    b = (b / se).unsqueeze(-1)
    out_v = v_a * a + v_b * b
    return out_v, out_lse


@pytest.mark.parametrize("num_tokens", [256, 613])
@pytest.mark.parametrize("num_heads", [8, 16])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_merge_state_v2_matches_torch_reference(num_tokens: int, num_heads: int, head_dim: int, dtype: torch.dtype):
    torch.manual_seed(0)

    v_a = torch.randn((num_tokens, num_heads, head_dim), device="cuda", dtype=dtype)
    v_b = torch.randn((num_tokens, num_heads, head_dim), device="cuda", dtype=dtype)
    s_a = torch.randn((num_tokens, num_heads), device="cuda", dtype=torch.float32)
    s_b = torch.randn((num_tokens, num_heads), device="cuda", dtype=torch.float32)

    # Inject some +inf as "empty segment" markers (sgl_kernel treats +inf as -inf in merge).
    mask_a = torch.rand((num_tokens, num_heads), device="cuda") < 0.1
    mask_b = torch.rand((num_tokens, num_heads), device="cuda") < 0.1
    both = mask_a & mask_b
    mask_a = mask_a & ~both
    mask_b = mask_b & ~both
    s_a = s_a.masked_fill(mask_a, float("inf"))
    s_b = s_b.masked_fill(mask_b, float("inf"))

    out_v, out_lse = flashinfer.merge_state_v2(v_a, s_a, v_b, s_b)
    ref_v, ref_lse = _merge_state_torch(v_a.float(), s_a, v_b.float(), s_b)

    rtol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(out_v.float(), ref_v.float(), rtol=rtol, atol=1e-3)
    torch.testing.assert_close(out_lse.float(), ref_lse.float(), rtol=rtol, atol=1e-3)

