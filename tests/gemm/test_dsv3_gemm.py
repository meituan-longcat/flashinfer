import pytest
import torch
import torch.nn.functional as F

from flashinfer.dsv3_gemm import dsv3_fused_a_gemm, dsv3_router_gemm


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 64])
@pytest.mark.parametrize("num_experts", [256, 384])
def test_dsv3_router_gemm_bf16_weights(num_tokens, num_experts):
    # Ported from `sgl_kernel/tests/test_dsv3_router_gemm.py` with smaller coverage.
    hidden_dim = 7168
    mat_a = torch.randn((num_tokens, hidden_dim), dtype=torch.bfloat16, device="cuda").contiguous()
    mat_b = torch.randn((num_experts, hidden_dim), dtype=torch.bfloat16, device="cuda").contiguous()

    bf16_ref = F.linear(mat_a, mat_b).float()
    float_ref = F.linear(mat_a.float(), mat_b.float())

    out = dsv3_router_gemm(mat_a, mat_b, out_dtype=torch.float32)
    torch.testing.assert_close(out, bf16_ref, rtol=1e-2, atol=1e-3, equal_nan=True)
    torch.testing.assert_close(out, float_ref, rtol=1e-2, atol=1e-3, equal_nan=True)


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 64])
@pytest.mark.parametrize("num_experts", [256, 384])
def test_dsv3_router_gemm_fp32_weights(num_tokens, num_experts):
    hidden_dim = 7168
    mat_a = torch.randn((num_tokens, hidden_dim), dtype=torch.bfloat16, device="cuda").contiguous()
    mat_b = torch.randn((num_experts, hidden_dim), dtype=torch.float32, device="cuda").contiguous()

    float_ref = F.linear(mat_a.float(), mat_b.float())
    out = dsv3_router_gemm(mat_a, mat_b, out_dtype=torch.float32)
    torch.testing.assert_close(out, float_ref, rtol=1e-3, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("kHdIn", [7168, 6144])
@pytest.mark.parametrize("kHdOut", [2112])
def test_dsv3_fused_a_gemm(num_tokens, kHdIn, kHdOut):
    # Ported from `sgl_kernel/tests/test_dsv3_fused_a_gemm.py`.
    mat_a = torch.randn((num_tokens, kHdIn), dtype=torch.bfloat16, device="cuda").contiguous()
    mat_b = torch.randn((kHdOut, kHdIn), dtype=torch.bfloat16, device="cuda").transpose(0, 1)

    ref = F.linear(mat_a, mat_b.T)
    out = dsv3_fused_a_gemm(mat_a, mat_b)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3, equal_nan=True)

