"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability, has_flashinfer_jit_cache
from flashinfer.testing.utils import dequantize_fp8
from sgl_kernel import sgl_per_token_group_quant_fp8


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    flashinfer.jit.build_jit_specs(
        [
            flashinfer.activation.gen_act_and_mul_fused_block_quant_module("silu"),
        ],
        verbose=False,
    )
    yield

def get_tma_aligned_scale(x):
    aligned_size = (x.shape[-2] + 3) // 4 * 4
    x_s = torch.empty(
        x.shape[:-2]
        + (x.shape[-1] // 128, aligned_size),
        device=x.device,
        dtype=torch.float32,
    ).permute(-1, -2)[: x.shape[-2], :]
    return x_s

def block_quant_sgl(x):
    # ref block quant out
    fp8_type = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_type).max
    fp8_min = -fp8_max
    ref_quant_out = torch.empty_like(
        x, device=x.device, dtype=fp8_type
    )
    eps = 1e-10
    ref_scale_out = get_tma_aligned_scale(x)
    sgl_per_token_group_quant_fp8(
        x,
        ref_quant_out,
        ref_scale_out,
        128,
        eps,
        fp8_min,
        fp8_max,
        scale_ue8m0=False,
    )
    return ref_quant_out, ref_scale_out

@pytest.mark.parametrize("dim", [128, 256, 512, 2048, 4096, 11008, 16384])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 16, 32, 64, 128, 512])
@pytest.mark.parametrize("enable_pdl", [True, False])
def test_fused_silu_mul_block_quant(dim, seq_len, enable_pdl):
    print(f"test_dim_{dim}_num_tokens_{seq_len}_enable_pdl_{enable_pdl} start")
    x = torch.randn(seq_len, 2 * dim).to(0).to(torch.bfloat16)
    major, _ = get_compute_capability(x.device)
    if major < 9 and enable_pdl:
        pytest.skip("PDL is only available for Hopper and later GPUs")
    y_ref = x[..., dim:] * torch.nn.functional.silu(x[..., :dim])
    y_ref, scale_ref = block_quant_sgl(y_ref)
    scale_out = get_tma_aligned_scale(y_ref)
    y, scale_out = flashinfer.activation.silu_and_mul_fuse_block_quant(x, scale_out, enable_pdl=enable_pdl)
    ref_dequanted_out = dequantize_fp8(
        y_ref.view(seq_len, -1), scale_ref, "K"
    )
    dequanted_out = dequantize_fp8(
        y.view(seq_len, -1),
        scale_out,
        "K",
    )
    torch.testing.assert_close(ref_dequanted_out.to(torch.float32), dequanted_out.to(torch.float32), rtol=8e-1, atol=1e-3)
    torch.testing.assert_close(scale_out.to(torch.float32), scale_ref.to(torch.float32), rtol=8e-1, atol=1e-3)
    print(f"test_dim_{dim}_num_tokens_{seq_len}_enable_pdl_{enable_pdl} passed")


if __name__ == "__main__":
    for dim in [128, 256, 512, 2048, 4096, 11008, 16384]:
        for seq_len in [1, 2, 4, 8, 16, 32, 64, 128, 512, 1024]:
            for enable_pdl in [True, False]:
                test_fused_silu_mul_block_quant(dim, seq_len, enable_pdl)
