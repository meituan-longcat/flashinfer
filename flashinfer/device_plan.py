"""
Device-side plan helpers (JIT).

Ported from sgl_kernel:
- run_device_plan_prefill_graph
"""

import functools
from pathlib import Path

import torch

from .jit import env as jit_env
from .jit.device_plan import gen_device_plan_module


@functools.cache
def _get_device_plan_module():
    # Prefer repo-root csrc/include when running from source checkout.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "device_plan_prefill_graph.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_device_plan_module().build_and_load()


def run_device_plan_prefill_graph(
    plan_info: torch.Tensor,
    int_workspace_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    batch_size: int,
    num_kv_heads: int,
    gqa_group_size: int,
) -> None:
    """
    Port of sgl_kernel.run_device_plan_prefill_graph.
    """
    _get_device_plan_module().run_device_plan_prefill_graph(
        plan_info,
        int_workspace_buffer,
        qo_indptr,
        kv_indptr,
        batch_size,
        num_kv_heads,
        gqa_group_size,
    )

