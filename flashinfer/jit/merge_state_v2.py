"""
JIT spec for merge_state_v2 (ported from sgl_kernel).
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_merge_state_v2_module() -> JitSpec:
    return gen_jit_spec(
        "merge_state_v2",
        [
            jit_env.FLASHINFER_CSRC_DIR / "merge_state_v2.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_merge_state_v2_binding.cu",
        ],
    )

