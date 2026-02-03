from flashinfer.jit import env as jit_env
from flashinfer.jit.core import JitSpec
from flashinfer.jit.core import gen_jit_spec


def gen_int8_scaled_mm_module() -> JitSpec:
    return gen_jit_spec(
        "int8_scaled_mm",
        [
            jit_env.FLASHINFER_CSRC_DIR / "int8_scaled_mm.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_int8_scaled_mm_binding.cu",
        ],
    )

