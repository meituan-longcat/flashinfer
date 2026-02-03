"""
KV-cache IO utilities.

Ported from `sgl_kernel.kvcacheio`.

Notes:
- Most `transfer_kv_*` functions are CUDA kernels (JIT via TVM-FFI).
- `*_direct*` variants in `sgl_kernel` are Python-side slicing + `copy_` (no custom CUDA kernel);
  we keep the same behavior here for correctness parity.
"""

import functools
from pathlib import Path

import torch

from .jit import env as jit_env
from .jit.kvcacheio import gen_kvcacheio_module


@functools.cache
def get_kvcacheio_module():
    # If running from a source checkout, prefer the repo-root `csrc/` and `include/`
    # so JIT can find the CUDA sources without needing a packaged `data/` directory.
    project_root = Path(__file__).resolve().parents[1].parent
    csrc_dir = project_root / "csrc"
    include_dir = project_root / "include"
    if (csrc_dir / "kvcacheio_transfer.cu").exists():
        jit_env.FLASHINFER_CSRC_DIR = csrc_dir
    if include_dir.exists():
        jit_env.FLASHINFER_INCLUDE_DIR = include_dir
    return gen_kvcacheio_module().build_and_load()


def is_hip() -> bool:
    return torch.version.hip is not None


_is_hip = is_hip()


def transfer_kv_per_layer(
    src_k: torch.Tensor,
    dst_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    """
    Copy KV items/pages from (src_k, src_v) to (dst_k, dst_v).

    Args:
        src_k/dst_k: source/destination key buffers (CUDA, contiguous).
        src_v/dst_v: source/destination value buffers (CUDA, contiguous).
        src_indices/dst_indices: int64 CUDA tensors of same length, mapping
            item i: copy from src_indices[i] -> dst_indices[i].
        item_size: bytes per item/page to copy (must be divisible by 8).
        block_quota/num_warps_per_block: launch tuning knobs (same as sgl_kernel).
    """
    get_kvcacheio_module().transfer_kv_per_layer(
        src_k,
        dst_k,
        src_v,
        dst_v,
        src_indices,
        dst_indices,
        item_size,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_per_layer_pf_lf(
    src_k: torch.Tensor,
    dst_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    item_size: int,
    src_layout_dim: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    get_kvcacheio_module().transfer_kv_per_layer_pf_lf(
        src_k,
        dst_k,
        src_v,
        dst_v,
        src_indices,
        dst_indices,
        layer_id,
        item_size,
        src_layout_dim,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_per_layer_ph_lf(
    src_k: torch.Tensor,
    dst_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    item_size: int,
    src_layout_dim: int,
    page_size: int,
    head_num: int,
    block_quota: int = 2,
    num_warps_per_block: int = 16 if _is_hip else 32,
) -> None:
    get_kvcacheio_module().transfer_kv_per_layer_ph_lf(
        src_k,
        dst_k,
        src_v,
        dst_v,
        src_indices,
        dst_indices,
        layer_id,
        item_size,
        src_layout_dim,
        page_size,
        head_num,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_all_layer(
    src_k_layers: torch.Tensor,
    dst_k_layers: torch.Tensor,
    src_v_layers: torch.Tensor,
    dst_v_layers: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    num_layers: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    get_kvcacheio_module().transfer_kv_all_layer(
        src_k_layers,
        dst_k_layers,
        src_v_layers,
        dst_v_layers,
        src_indices,
        dst_indices,
        item_size,
        num_layers,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_all_layer_lf_pf(
    src_k_layers: torch.Tensor,
    dst_k: torch.Tensor,
    src_v_layers: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    dst_layout_dim: int,
    num_layers: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    get_kvcacheio_module().transfer_kv_all_layer_lf_pf(
        src_k_layers,
        dst_k,
        src_v_layers,
        dst_v,
        src_indices,
        dst_indices,
        item_size,
        dst_layout_dim,
        num_layers,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_all_layer_lf_ph(
    src_k_layers: torch.Tensor,
    dst_k: torch.Tensor,
    src_v_layers: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    dst_layout_dim: int,
    num_layers: int,
    page_size: int,
    head_num: int,
    block_quota: int = 2,
    num_warps_per_block: int = 16 if _is_hip else 32,
) -> None:
    get_kvcacheio_module().transfer_kv_all_layer_lf_ph(
        src_k_layers,
        dst_k,
        src_v_layers,
        dst_v,
        src_indices,
        dst_indices,
        item_size,
        dst_layout_dim,
        num_layers,
        page_size,
        head_num,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_per_layer_mla(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    get_kvcacheio_module().transfer_kv_per_layer_mla(
        src,
        dst,
        src_indices,
        dst_indices,
        item_size,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_per_layer_mla_pf_lf(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    item_size: int,
    src_layout_dim: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    get_kvcacheio_module().transfer_kv_per_layer_mla_pf_lf(
        src,
        dst,
        src_indices,
        dst_indices,
        layer_id,
        item_size,
        src_layout_dim,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_all_layer_mla(
    src_layers: torch.Tensor,
    dst_layers: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    num_layers: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    get_kvcacheio_module().transfer_kv_all_layer_mla(
        src_layers,
        dst_layers,
        src_indices,
        dst_indices,
        item_size,
        num_layers,
        block_quota,
        num_warps_per_block,
    )


def transfer_kv_all_layer_mla_lf_pf(
    src_layers: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    dst_layout_dim: int,
    num_layers: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    get_kvcacheio_module().transfer_kv_all_layer_mla_lf_pf(
        src_layers,
        dst,
        src_indices,
        dst_indices,
        item_size,
        dst_layout_dim,
        num_layers,
        block_quota,
        num_warps_per_block,
    )


def _transfer_page_direct(
    src_buffer: torch.Tensor,
    dst_buffer: torch.Tensor,
    src_page_index: int,
    dst_page_index: int,
    page_size: int,
) -> None:
    dst_buffer.narrow(0, dst_page_index, page_size).copy_(
        src_buffer.narrow(0, src_page_index, page_size),
        non_blocking=True,
    )


def transfer_kv_direct(
    src_layers: list[torch.Tensor],
    dst_layers: list[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    page_size: int,
) -> None:
    # Mirror sgl_kernel: coalesce consecutive (src,dst) runs and slice+copy_.
    assert len(src_layers) == len(dst_layers), "Source and destination layers must have the same number of layers"
    assert src_indices.numel() == dst_indices.numel(), "Source and destination indices must have the same length"
    assert page_size > 0, "Page size must be positive"
    assert src_indices.numel() % page_size == 0, "Source indices size must be divisible by page size"

    src_indices_cpu = src_indices.cpu()
    dst_indices_cpu = dst_indices.cpu()
    num_indices = src_indices_cpu.numel()
    num_layers = len(src_layers)

    src_ptr = src_indices_cpu.view(-1).to(torch.int64)
    dst_ptr = dst_indices_cpu.view(-1).to(torch.int64)

    start_index = 0
    for i in range(num_indices):
        if i < num_indices - 1:
            src_diff = int(src_ptr[i + 1].item()) - int(src_ptr[i].item())
            dst_diff = int(dst_ptr[i + 1].item()) - int(dst_ptr[i].item())
            if src_diff == 1 and dst_diff == 1:
                continue
            end_index = i + 1
        else:
            end_index = num_indices

        src_index = int(src_ptr[start_index].item())
        dst_index = int(dst_ptr[start_index].item())
        num_tokens = end_index - start_index
        for j in range(num_layers):
            _transfer_page_direct(src_layers[j], dst_layers[j], src_index, dst_index, num_tokens)
        start_index = end_index


def transfer_kv_all_layer_direct_lf_pf(
    src_ptrs: list[torch.Tensor],
    dst_ptrs: list[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    page_size: int,
) -> None:
    # Port of sgl_kernel: page-first direct copy, layer-first -> page-first.
    assert src_indices.numel() == dst_indices.numel()
    assert page_size > 0
    assert src_indices.numel() % page_size == 0

    src_indices_cpu = src_indices.cpu()
    dst_indices_cpu = dst_indices.cpu()
    num_pages = src_indices_cpu.numel() // page_size

    is_mla = len(dst_ptrs) == 1
    num_layers = len(src_ptrs) if is_mla else len(src_ptrs) // 2

    for i in range(num_pages):
        s_index = int(src_indices_cpu[i * page_size].item())
        d_index = int(dst_indices_cpu[i * page_size].item()) // page_size
        for j in range(num_layers):
            _transfer_page_direct(
                src_ptrs[j],
                dst_ptrs[0].select(0, d_index).select(0, j),
                s_index,
                0,
                page_size,
            )
            if not is_mla:
                _transfer_page_direct(
                    src_ptrs[j + num_layers],
                    dst_ptrs[1].select(0, d_index).select(0, j),
                    s_index,
                    0,
                    page_size,
                )


def transfer_kv_per_layer_direct_pf_lf(
    src_ptrs: list[torch.Tensor],
    dst_ptrs: list[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    page_size: int,
) -> None:
    # Port of sgl_kernel: page-first -> layer-first for a given start layer.
    assert src_indices.numel() == dst_indices.numel()
    assert page_size > 0
    assert src_indices.numel() % page_size == 0

    src_indices_cpu = src_indices.cpu()
    dst_indices_cpu = dst_indices.cpu()
    num_pages = src_indices_cpu.numel() // page_size

    is_mla = len(src_ptrs) == 1
    num_layers = len(dst_ptrs) if is_mla else len(dst_ptrs) // 2

    for i in range(num_pages):
        s_index = int(src_indices_cpu[i * page_size].item()) // page_size
        d_index = int(dst_indices_cpu[i * page_size].item())
        for j in range(num_layers):
            _transfer_page_direct(
                src_ptrs[0].select(0, s_index).select(0, layer_id + j),
                dst_ptrs[j],
                0,
                d_index,
                page_size,
            )
            if not is_mla:
                _transfer_page_direct(
                    src_ptrs[1].select(0, s_index).select(0, layer_id + j),
                    dst_ptrs[j + num_layers],
                    0,
                    d_index,
                    page_size,
                )

