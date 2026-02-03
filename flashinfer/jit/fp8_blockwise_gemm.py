from flashinfer.jit import env as jit_env
from flashinfer.jit.core import JitSpec
from flashinfer.jit.core import gen_jit_spec


def gen_fp8_blockwise_gemm_module() -> JitSpec:
    return gen_jit_spec(
        "fp8_blockwise_gemm",
        [
            jit_env.FLASHINFER_CSRC_DIR / "fp8_blockwise_gemm.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_fp8_blockwise_gemm_binding.cu",
        ],
    )

