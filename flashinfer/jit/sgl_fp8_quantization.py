from flashinfer.jit import env as jit_env
from flashinfer.jit.core import JitSpec
from flashinfer.jit.core import gen_jit_spec


def gen_sgl_fp8_quantization_module() -> JitSpec:
    return gen_jit_spec(
        "sgl_fp8_quantization",
        [
            jit_env.FLASHINFER_CSRC_DIR / "sgl_fp8_quantization.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_sgl_fp8_quantization_binding.cu",
        ],
    )

