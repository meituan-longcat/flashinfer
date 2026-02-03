"""
JIT spec for MoE helper kernels.
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_moe_align_module() -> JitSpec:
    return gen_jit_spec(
        "moe_align",
        [
            jit_env.FLASHINFER_CSRC_DIR / "moe_align_block_size.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_moe_align_binding.cu",
        ],
    )

