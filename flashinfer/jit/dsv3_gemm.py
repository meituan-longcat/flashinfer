"""
JIT spec for DeepSeek-V3 min-latency GEMM kernels ported from sgl_kernel:
- dsv3_router_gemm (float output, bf16 activations)
- dsv3_fused_a_gemm (bf16 output, small batch tokens)
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_dsv3_gemm_module() -> JitSpec:
    return gen_jit_spec(
        "dsv3_gemm",
        [
            jit_env.FLASHINFER_CSRC_DIR / "dsv3_router_gemm_float_out.cu",
            jit_env.FLASHINFER_CSRC_DIR / "dsv3_router_gemm.cu",
            jit_env.FLASHINFER_CSRC_DIR / "dsv3_fused_a_gemm.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_dsv3_gemm_binding.cu",
        ],
        extra_ldflags=["-lcublas", "-lcublasLt"],
    )

