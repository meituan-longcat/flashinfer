"""
JIT spec for DeepSeek v3.2 optimized fast topk kernels.
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_fast_topk_module() -> JitSpec:
    return gen_jit_spec(
        "fast_topk",
        [
            jit_env.FLASHINFER_CSRC_DIR / "fast_topk_ds_v32.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_fast_topk_binding.cu",
        ],
    )

