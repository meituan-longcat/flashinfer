"""
JIT spec for embedding-scaling kernels ported from sgl_kernel.
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_embedding_scaling_module() -> JitSpec:
    return gen_jit_spec(
        "embedding_scaling",
        [
            jit_env.FLASHINFER_CSRC_DIR / "embedding_scaling.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_embedding_scaling_binding.cu",
        ],
    )

