"""
JIT spec for device-side prefill planning (cuda-graph).
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_device_plan_module() -> JitSpec:
    return gen_jit_spec(
        "device_plan",
        [
            jit_env.FLASHINFER_CSRC_DIR / "device_plan_prefill_graph.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_device_plan_binding.cu",
        ],
    )

