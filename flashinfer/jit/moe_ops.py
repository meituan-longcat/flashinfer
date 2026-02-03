"""
JIT spec for sgl-kernel-compatible MoE ops:
- topk_softmax
- moe_fused_gate
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_moe_ops_module() -> JitSpec:
    return gen_jit_spec(
        "moe_ops",
        [
            jit_env.FLASHINFER_CSRC_DIR / "moe_topk_softmax.cu",
            jit_env.FLASHINFER_CSRC_DIR / "moe_fused_gate.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_moe_ops_binding.cu",
        ],
    )

