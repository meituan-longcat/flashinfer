import pytest
import torch

import flashinfer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _torch_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias):
    # Ported from sgl_kernel/tests/test_fp8_gemm.py
    o = torch.matmul(a.to(torch.float32), b.to(torch.float32)).to(torch.float32)
    o = o * scale_a.view(-1, 1)
    o = o * scale_b.view(1, -1)
    o = o.to(out_dtype)
    if bias is not None:
        o = o + bias.view(1, -1)
    return o


def _get_fp8_dtype():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn not available")
    return torch.float8_e4m3fn


@pytest.mark.parametrize("M", [1, 128, 512])
@pytest.mark.parametrize("N", [16, 128, 512])
@pytest.mark.parametrize("K", [512, 1024, 4096])
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_fp8_scaled_mm_matches_reference(M, N, K, with_bias, out_dtype):
    # Ported from sgl_kernel/tests/test_fp8_gemm.py (reduced ranges).
    fp8_dtype = _get_fp8_dtype()
    fp8_info = torch.finfo(fp8_dtype)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    device = "cuda"
    a_fp32 = (torch.rand(M, K, dtype=torch.float32, device=device) - 0.5) * 2 * fp8_max
    a_fp8 = a_fp32.clamp(min=fp8_min, max=fp8_max).to(fp8_dtype)

    b_fp32 = (torch.rand(N, K, dtype=torch.float32, device=device) - 0.5) * 2 * fp8_max
    b_fp8 = b_fp32.clamp(min=fp8_min, max=fp8_max).to(fp8_dtype).t()
    # b_fp8 is column-major view (stride(0)==1) after transpose.

    scale_a = torch.randn((M,), device=device, dtype=torch.float32) * 0.001
    scale_b = torch.randn((N,), device=device, dtype=torch.float32) * 0.001
    bias = torch.randn((N,), device=device, dtype=out_dtype) if with_bias else None

    ref = _torch_scaled_mm(a_fp8, b_fp8, scale_a, scale_b, out_dtype, bias)
    out = flashinfer.fp8_scaled_mm(a_fp8, b_fp8, scale_a, scale_b, out_dtype, bias)

    # Same tolerance as sgl_kernel test
    torch.testing.assert_close(out, ref, rtol=0.02, atol=1.0)

