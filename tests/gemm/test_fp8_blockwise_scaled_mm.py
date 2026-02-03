from __future__ import annotations

from typing import Type

import pytest
import torch

import flashinfer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cdiv(a: int, b: int) -> int:
    return -(a // -b)


def _scale_shape(shape, group_shape):
    # Ported from sgl_kernel/tests/test_fp8_blockwise_gemm.py
    assert len(shape) == len(group_shape)
    return tuple(_cdiv(shape[i], group_shape[i]) for i in range(len(group_shape)))


def _baseline_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: Type[torch.dtype],
) -> torch.Tensor:
    # Ported from sgl_kernel/tests/test_fp8_blockwise_gemm.py
    def group_broadcast(t, shape):
        for i, s in enumerate(shape):
            if t.shape[i] != s and t.shape[i] != 1:
                assert s % t.shape[i] == 0
                t = (
                    t.unsqueeze(i + 1)
                    .expand(*t.shape[: i + 1], s // t.shape[i], *t.shape[i + 1 :])
                    .flatten(i, i + 1)
                )
        return t

    scale_a = group_broadcast(scale_a, a.shape)
    scale_b = group_broadcast(scale_b, b.shape)
    out = torch.mm((scale_a * a.to(torch.float32)), (scale_b * b.to(torch.float32))).to(out_dtype)
    return out


def _get_fp8_dtype():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn not available")
    return torch.float8_e4m3fn


@pytest.mark.parametrize("M", [1, 127, 512])
@pytest.mark.parametrize("N", [128, 512, 1024])
@pytest.mark.parametrize("K", [512, 1024, 4096])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_fp8_blockwise_scaled_mm_matches_reference(M, N, K, out_dtype):
    # Ported from sgl_kernel/tests/test_fp8_blockwise_gemm.py (reduced ranges).
    fp8_dtype = _get_fp8_dtype()
    fp8_info = torch.finfo(fp8_dtype)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    device = "cuda"
    a_fp32 = (torch.rand(M, K, dtype=torch.float32, device=device) - 0.5) * 2 * fp8_max
    a_fp8 = a_fp32.clamp(min=fp8_min, max=fp8_max).to(fp8_dtype).contiguous()

    b_fp32 = (torch.rand(N, K, dtype=torch.float32, device=device) - 0.5) * 2 * fp8_max
    b_fp8 = b_fp32.clamp(min=fp8_min, max=fp8_max).to(fp8_dtype).t()

    scale_a_group_shape = (1, 128)
    scale_b_group_shape = (128, 128)
    scale_a_shape = _scale_shape(a_fp8.shape, scale_a_group_shape)  # (M, K/128)
    scale_b_shape = _scale_shape(b_fp8.shape, scale_b_group_shape)  # (K/128, N/128)
    scale_a = torch.randn(scale_a_shape, device=device, dtype=torch.float32) * 0.001
    scale_b = torch.randn(scale_b_shape, device=device, dtype=torch.float32) * 0.001

    # Match sgl_kernel: make them "column-major" views (stride(0)==1) by t().contiguous().t()
    scale_a = scale_a.t().contiguous().t()
    scale_b = scale_b.t().contiguous().t()

    ref = _baseline_scaled_mm(a_fp8, b_fp8, scale_a, scale_b, out_dtype)
    out = flashinfer.fp8_blockwise_scaled_mm(a_fp8, b_fp8, scale_a, scale_b, out_dtype)

    torch.testing.assert_close(out, ref, rtol=0.02, atol=1.0)

