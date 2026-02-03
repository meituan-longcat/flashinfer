"""
JIT spec for speculative decoding helper ops ported from sgl_kernel:
- ngram_matching
- resolve_future_tensors
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_speculative_module() -> JitSpec:
    return gen_jit_spec(
        "speculative",
        [
            jit_env.FLASHINFER_CSRC_DIR / "ngram_matching.cu",
            jit_env.FLASHINFER_CSRC_DIR / "resolve_future_tensors.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_speculative_binding.cu",
        ],
    )

