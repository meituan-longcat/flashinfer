import pytest
import torch

import flashinfer


def _gptq_marlin_repack_reference(
    b_q_weight_cpu: torch.Tensor,
    perm_cpu: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    """CPU reference for `gptq_marlin_repack` (ported from the CUDA kernel).

    Input:
      - b_q_weight_cpu: int32 CPU, shape [size_k / pack_factor, size_n]
      - perm_cpu: int32 CPU 1D; empty means no perm (no act_order)
    Output:
      - int32 CPU, shape [size_k / 16, size_n * 16 / pack_factor]
    """
    assert b_q_weight_cpu.device.type == "cpu"
    assert b_q_weight_cpu.dtype == torch.int32
    assert perm_cpu.device.type == "cpu"
    assert perm_cpu.dtype == torch.int32
    assert num_bits in (4, 8)

    def _as_u32(x: int) -> int:
        # Interpret x as uint32 bits (avoid Python negative shifts).
        return int(x) & 0xFFFFFFFF

    def _u32_to_i32(u: int) -> int:
        # Store uint32 bit-pattern into a signed int32 tensor (two's complement).
        u &= 0xFFFFFFFF
        return u if u < 0x80000000 else (u - 0x100000000)

    pack_factor = 32 // num_bits
    tile_k = 16
    tile_n = 64
    assert size_k % tile_k == 0
    assert size_n % tile_n == 0

    k_tiles = size_k // tile_k
    n_tiles = size_n // tile_n
    tile_size_words = tile_k * tile_n // pack_factor

    # Flattened layout matches the CUDA kernel: (k_tile_id * n_tiles + n_tile_id) contiguous blocks.
    out_flat = torch.empty((k_tiles * n_tiles * tile_size_words,), dtype=torch.int32, device="cpu")

    mask = (1 << num_bits) - 1
    has_perm = perm_cpu.numel() != 0
    if has_perm:
        assert perm_cpu.numel() == size_k

    # Kernel constants.
    tc_offsets = (0, 1, 8, 9)

    for k_tile_id in range(k_tiles):
        first_k = k_tile_id * tile_k
        for n_tile_id in range(n_tiles):
            first_n = n_tile_id * tile_n
            out_offset = (k_tile_id * n_tiles + n_tile_id) * tile_size_words

            # Replicate the warp/thread mapping used in the kernel (4 warps, 32 threads each).
            for warp_id in range(4):
                for th_id in range(32):
                    tc_col = th_id // 4
                    tc_row = (th_id % 4) * 2
                    cur_n = warp_id * 16 + tc_col  # 0..63

                    vals = [0] * 8
                    for i, off in enumerate(tc_offsets):
                        k_idx = tc_row + off  # 0..15
                        if has_perm:
                            src_k = int(perm_cpu[first_k + k_idx].item())
                            src_k_packed = src_k // pack_factor
                            src_k_pos = src_k % pack_factor
                        else:
                            src_k = first_k + k_idx
                            src_k_packed = src_k // pack_factor
                            src_k_pos = src_k % pack_factor

                        # b_q_weight is int32 but represents packed uint32 bits.
                        w1_u = _as_u32(b_q_weight_cpu[src_k_packed, first_n + cur_n].item())
                        w2_u = _as_u32(b_q_weight_cpu[src_k_packed, first_n + cur_n + 8].item())
                        vals[i] = (w1_u >> (src_k_pos * num_bits)) & mask
                        vals[4 + i] = (w2_u >> (src_k_pos * num_bits)) & mask

                    if num_bits == 4:
                        pack_idx = (0, 2, 4, 6, 1, 3, 5, 7)
                        res = 0
                        for i in range(8):
                            res |= (vals[pack_idx[i]] & mask) << (i * 4)
                        out_flat[out_offset + th_id * 4 + warp_id] = _u32_to_i32(res)
                    else:
                        pack_idx = (0, 2, 1, 3)
                        res1 = 0
                        res2 = 0
                        for i in range(4):
                            res1 |= (vals[pack_idx[i]] & mask) << (i * 8)
                            res2 |= (vals[4 + pack_idx[i]] & mask) << (i * 8)
                        out_flat[out_offset + th_id * 8 + (warp_id * 2) + 0] = _u32_to_i32(res1)
                        out_flat[out_offset + th_id * 8 + (warp_id * 2) + 1] = _u32_to_i32(res2)

    out = out_flat.view(k_tiles, n_tiles * tile_size_words)
    return out


@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("has_perm", [False, True])
@pytest.mark.parametrize("size_k,size_n", [(128, 64), (256, 64), (128, 256)])
def test_gptq_marlin_repack_matches_cpu_reference(num_bits: int, has_perm: bool, size_k: int, size_n: int):
    """FlashInfer gptq_marlin_repack correctness test.

    This is adapted from `sgl_kernel/tests/test_marlin_repack.py`, but uses an
    in-repo CPU reference implementation (so it doesn't depend on sglang).
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    device = "cuda"
    pack_factor = 32 // num_bits

    # b_q_weight is a packed GPTQ layout: [size_k / pack_factor, size_n]
    b_q_weight = torch.randint(
        0,
        2**31 - 1,
        (size_k // pack_factor, size_n),
        device=device,
        dtype=torch.int32,
    )

    if has_perm:
        perm = torch.randperm(size_k, device=device).to(torch.int32)
    else:
        perm = torch.empty((0,), device=device, dtype=torch.int32)

    out = flashinfer.gptq_marlin_repack(b_q_weight, perm, size_k, size_n, num_bits)
    assert out.is_cuda and out.dtype == torch.int32
    assert list(out.shape) == [size_k // 16, size_n * 16 // pack_factor]

    ref = _gptq_marlin_repack_reference(
        b_q_weight.cpu(), perm.cpu(), size_k=size_k, size_n=size_n, num_bits=num_bits
    )

    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

