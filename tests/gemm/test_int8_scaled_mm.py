import pytest
import torch

import flashinfer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _to_int8(t: torch.Tensor) -> torch.Tensor:
    # Ported from sgl_kernel/tests/test_int8_gemm.py
    return torch.round(t.clamp(min=-128, max=127)).to(dtype=torch.int8)


def _torch_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias):
    # Ported from sgl_kernel/tests/test_int8_gemm.py
    o = torch.matmul(a.to(torch.float32), b.to(torch.float32)).to(torch.float32)
    o = o * scale_a.view(-1, 1) * scale_b.view(1, -1)
    if bias is not None:
        o = o + bias
    return o.to(out_dtype)


@pytest.mark.parametrize("M", [1, 32, 128, 512])
@pytest.mark.parametrize("N", [16, 128, 512])
@pytest.mark.parametrize("K", [512, 1024, 4096])
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_int8_scaled_mm_matches_reference(M, N, K, with_bias, out_dtype):
    # Ported from sgl_kernel/tests/test_int8_gemm.py (reduced ranges).
    device = "cuda"
    # mat_a: [M, K] row-major contiguous
    a = _to_int8(torch.randn((M, K), device=device) * 5).contiguous()
    # mat_b: [K, N] column-major view (stride(0)==1) after transpose
    b = _to_int8(torch.randn((N, K), device=device).t() * 5)

    scale_a = torch.randn((M,), device=device, dtype=torch.float32)
    scale_b = torch.randn((N,), device=device, dtype=torch.float32)
    bias = torch.randn((N,), device=device, dtype=out_dtype) * 10 if with_bias else None

    ref = _torch_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)
    out = flashinfer.int8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)
    torch.testing.assert_close(out, ref)

