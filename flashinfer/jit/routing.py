from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_routing_module() -> JitSpec:
    return gen_jit_spec(
        "routing_flash",
        [
            jit_env.FLASHINFER_CSRC_DIR / "routing_flash.cu",
        ],
    )
