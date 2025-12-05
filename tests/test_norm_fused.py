#!/usr/bin/env python3
"""
Test script for rmsnorm_fused_parallel kernel
"""

import torch
import flashinfer


def rmsnorm_reference(x, w, eps=1e-6):
    """Reference implementation of RMS normalization"""
    orig_dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x * w.float()
    x = x.to(orig_dtype)
    return x


def test_rmsnorm_fused_parallel():
    """Test rmsnorm_fused_parallel with different dimensions"""

    print("=" * 60)
    print("Testing rmsnorm_fused_parallel kernel")
    print("=" * 60)

    # Test configurations
    test_cases = [
        (2, 1024, 2048),    # batch_size=2, dim1=1024, dim2=2048
        (4, 512, 1024),     # batch_size=4, dim1=512, dim2=1024
        (8, 3072, 4096),    # batch_size=8, dim1=3072, dim2=4096
        (1, 128, 256),      # batch_size=1, dim1=128, dim2=256
        (16, 4096, 4096),   # batch_size=16, dim1=4096, dim2=4096 (equal dims)
        (2, 512, 64),       # batch_size=2, dim1=512, dim2=64 (large difference)
    ]

    for batch_size, dim1, dim2 in test_cases:
        print(f"\nTest case: batch_size={batch_size}, dim1={dim1}, dim2={dim2}")

        # Create test tensors
        input1 = torch.randn(batch_size, dim1, dtype=torch.float16, device="cuda")
        weight1 = torch.randn(dim1, dtype=torch.float16, device="cuda")

        input2 = torch.randn(batch_size, dim2, dtype=torch.float16, device="cuda")
        weight2 = torch.randn(dim2, dtype=torch.float16, device="cuda")

        eps = 1e-6

        # Compute reference outputs
        output1_ref = rmsnorm_reference(input1, weight1, eps)
        output2_ref = rmsnorm_reference(input2, weight2, eps)

        # Compute parallel fused outputs
        output1_parallel, output2_parallel = flashinfer.rmsnorm_fused_parallel(
            input1, weight1, input2, weight2, eps=eps
        )

        # Check results
        rtol, atol = 1e-3, 1e-3

        match1 = torch.allclose(output1_parallel, output1_ref, rtol=rtol, atol=atol)
        match2 = torch.allclose(output2_parallel, output2_ref, rtol=rtol, atol=atol)

        if match1 and match2:
            print(f"  ✓ PASSED")
            print(f"    Output1 max diff: {(output1_parallel - output1_ref).abs().max().item():.6e}")
            print(f"    Output2 max diff: {(output2_parallel - output2_ref).abs().max().item():.6e}")
        else:
            print(f"  ✗ FAILED")
            if not match1:
                print(f"    Output1 max diff: {(output1_parallel - output1_ref).abs().max().item():.6e}")
            if not match2:
                print(f"    Output2 max diff: {(output2_parallel - output2_ref).abs().max().item():.6e}")

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    test_rmsnorm_fused_parallel()
