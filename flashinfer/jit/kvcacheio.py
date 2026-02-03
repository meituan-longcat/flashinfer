"""
JIT spec for KV-cache IO kernels (ported from sgl_kernel).
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_kvcacheio_module() -> JitSpec:
    return gen_jit_spec(
        "kvcacheio",
        [
            jit_env.FLASHINFER_CSRC_DIR / "kvcacheio_transfer.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_kvcacheio_binding.cu",
        ],
    )

