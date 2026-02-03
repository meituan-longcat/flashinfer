"""
JIT spec for Marlin helper ops ported from sgl_kernel:
- gptq_marlin_repack
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_marlin_module() -> JitSpec:
    return gen_jit_spec(
        "marlin",
        [
            jit_env.FLASHINFER_CSRC_DIR / "gptq_marlin_repack.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_marlin_binding.cu",
        ],
    )

