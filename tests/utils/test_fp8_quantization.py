import itertools

import pytest
import torch

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _has_triton = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    _has_triton = False

from flashinfer.sgl_fp8_quantization import (
    sgl_per_tensor_quant_fp8,
    sgl_per_token_group_quant_fp8,
    sgl_per_token_group_quant_int8,
    sgl_per_token_quant_fp8,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _get_fp8_e4m3_dtype():
    if hasattr(torch, "float8_e4m3fn"):
        return torch.float8_e4m3fn
    pytest.skip("torch.float8_e4m3fn not available")


def _torch_scaled_fp8_quant(tensor: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    fp8_dtype = _get_fp8_e4m3_dtype()
    finfo = torch.finfo(fp8_dtype)
    scale = inv_scale.reciprocal()
    q = (tensor.to(torch.float32) * scale).clamp(min=finfo.min, max=finfo.max)
    return q.to(fp8_dtype)


@pytest.mark.parametrize(
    "num_tokens,hidden_dim",
    list(itertools.product([128, 256], [512, 2048])),
)
def test_per_tensor_quant_fp8_matches_reference(num_tokens: int, hidden_dim: int):
    fp8_dtype = _get_fp8_e4m3_dtype()
    x = torch.rand((num_tokens, hidden_dim), dtype=torch.float16, device="cuda")

    out_q = torch.empty_like(x, device="cuda", dtype=fp8_dtype)
    out_s = torch.zeros((1,), device="cuda", dtype=torch.float32)
    sgl_per_tensor_quant_fp8(x, out_q, out_s, is_static=False)

    ref = _torch_scaled_fp8_quant(x, out_s)
    torch.testing.assert_close(out_q.float(), ref.float(), rtol=1e-3, atol=1e-3)

    scale = torch.rand((1,), device="cuda", dtype=torch.float32)
    out_q2 = torch.empty_like(x, device="cuda", dtype=fp8_dtype)
    sgl_per_tensor_quant_fp8(x, out_q2, scale, is_static=True)
    ref2 = _torch_scaled_fp8_quant(x, scale)
    torch.testing.assert_close(out_q2.float(), ref2.float(), rtol=1e-3, atol=1e-3)


def _torch_per_token_fp8_quant(x: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    fp8_dtype = _get_fp8_e4m3_dtype()
    finfo = torch.finfo(fp8_dtype)
    inv_scale = inv_scale.view(-1, 1)
    scale = inv_scale.reciprocal()
    q = (x.to(torch.float32) * scale).clamp(min=finfo.min, max=finfo.max)
    return q.to(fp8_dtype)


@pytest.mark.parametrize(
    "num_tokens,hidden_dim",
    list(itertools.product([128, 256], [512, 1368, 2048])),
)
def test_per_token_quant_fp8_matches_reference(num_tokens: int, hidden_dim: int):
    fp8_dtype = _get_fp8_e4m3_dtype()
    x = torch.rand((num_tokens, hidden_dim), dtype=torch.float16, device="cuda")

    out_q = torch.empty_like(x, device="cuda", dtype=fp8_dtype)
    out_s = torch.zeros((num_tokens,), device="cuda", dtype=torch.float32)
    sgl_per_token_quant_fp8(x, out_q, out_s)

    ref = _torch_per_token_fp8_quant(x, out_s)
    torch.testing.assert_close(out_q.float(), ref.float(), rtol=1e-3, atol=1e-3)


def _alloc_group_scales(
    x: torch.Tensor, group_size: int, column_major_scales: bool, scale_tma_aligned: bool
):
    num_groups = x.shape[-1] // group_size
    if column_major_scales:
        if scale_tma_aligned:
            aligned_size = (x.shape[-2] + 3) // 4 * 4
            s = torch.empty(
                x.shape[:-2] + (num_groups, aligned_size),
                device=x.device,
                dtype=torch.float32,
            ).permute(-1, -2)[: x.shape[-2], :]
        else:
            s = torch.empty(
                (num_groups,) + x.shape[:-1],
                device=x.device,
                dtype=torch.float32,
            ).permute(-1, -2)
    else:
        s = torch.empty(x.shape[:-1] + (num_groups,), device=x.device, dtype=torch.float32)
    return s


def _torch_per_token_group_quant(
    x: torch.Tensor, group_size: int, eps: float, dst_dtype: torch.dtype
):
    if dst_dtype == torch.int8:
        qmax = float(torch.iinfo(torch.int8).max)
        qmin = float(torch.iinfo(torch.int8).min)
    else:
        finfo = torch.finfo(dst_dtype)
        qmax = float(finfo.max)
        qmin = float(finfo.min)

    num_tokens, hidden_dim = x.shape
    num_groups = hidden_dim // group_size
    x_f = x.to(torch.float32)

    q = torch.empty((num_tokens, hidden_dim), device=x.device, dtype=dst_dtype)
    s = torch.empty((num_tokens, num_groups), device=x.device, dtype=torch.float32)
    eps_t = torch.tensor(eps, device=x.device)
    for g in range(num_groups):
        sl = x_f[:, g * group_size : (g + 1) * group_size]
        absmax = torch.maximum(sl.abs().amax(dim=1), eps_t)
        scale = absmax / qmax
        s[:, g] = scale
        q_f = (sl / scale.view(-1, 1)).clamp(qmin, qmax)
        q[:, g * group_size : (g + 1) * group_size] = q_f.to(dst_dtype)
    return q, s


if _has_triton:

    @triton.jit
    def _triton_per_token_group_quant_8bit_rowmajor(
        # Pointers
        y_ptr,
        y_q_ptr,
        y_s_ptr,
        # Stride (elements) between groups
        y_stride,
        # Columns in this group
        N,
        # Avoid divide-by-zero
        eps,
        # Clamp range
        qmin,
        qmax,
        # Meta
        BLOCK: tl.constexpr,
    ):
        g_id = tl.program_id(0)
        y_ptr += g_id * y_stride
        y_q_ptr += g_id * y_stride
        y_s_ptr += g_id

        cols = tl.arange(0, BLOCK)
        mask = cols < N
        y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        absmax = tl.maximum(tl.max(tl.abs(y)), eps)
        y_s = absmax / qmax
        y_s_inv = 1.0 / y_s

        y_q = tl.clamp(y * y_s_inv, qmin, qmax).to(y_q_ptr.dtype.element_ty)
        tl.store(y_q_ptr + cols, y_q, mask=mask)
        tl.store(y_s_ptr, y_s)

    @triton.jit
    def _triton_per_token_group_quant_8bit_colmajor(
        # Pointers
        y_ptr,
        y_q_ptr,
        y_s_ptr,
        # Group size
        group_size,
        # Num columns of y (hidden_dim)
        y_num_columns,
        # Stride from one scale column to next (elements)
        y_s_col_stride,
        # Avoid divide-by-zero
        eps,
        # Clamp range
        qmin,
        qmax,
        # Meta
        BLOCK: tl.constexpr,
    ):
        g_id = tl.program_id(0)
        y_ptr += g_id * group_size
        y_q_ptr += g_id * group_size

        blocks_per_row = y_num_columns // group_size
        scale_col = g_id % blocks_per_row
        scale_row = g_id // blocks_per_row
        y_s_ptr += scale_col * y_s_col_stride + scale_row

        cols = tl.arange(0, BLOCK)
        mask = cols < group_size
        y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        absmax = tl.maximum(tl.max(tl.abs(y)), eps)
        y_s = absmax / qmax
        y_q = tl.clamp(y / y_s, qmin, qmax).to(y_q_ptr.dtype.element_ty)

        tl.store(y_q_ptr + cols, y_q, mask=mask)
        tl.store(y_s_ptr, y_s)


@pytest.mark.parametrize(
    "num_tokens, hidden_dim, group_size, dst_dtype, column_major_scales, scale_tma_aligned",
    list(
        itertools.product(
            [127, 128, 512],
            [256, 512, 1024],
            [8, 16, 32, 64, 128],
            [torch.int8, None],
            [False, True],
            [False, True],
        )
    ),
)
def test_per_token_group_quant_8bit_matches_reference(
    num_tokens, hidden_dim, group_size, dst_dtype, column_major_scales, scale_tma_aligned
):
    if not _has_triton:
        pytest.skip("triton is required for per-token-group quant reference (to match sgl_kernel tests)")
    if not column_major_scales and scale_tma_aligned:
        return
    if hidden_dim % group_size != 0:
        return

    fp8_dtype = _get_fp8_e4m3_dtype()
    dst_dtype = fp8_dtype if dst_dtype is None else dst_dtype

    x = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.float16).contiguous()

    out_q = torch.empty_like(x, device="cuda", dtype=dst_dtype)
    out_s = _alloc_group_scales(x, group_size, column_major_scales, scale_tma_aligned)

    eps = 1e-10
    if dst_dtype == torch.int8:
        iinfo = torch.iinfo(torch.int8)
        sgl_per_token_group_quant_int8(x, out_q, out_s, group_size, eps, float(iinfo.min), float(iinfo.max))
    else:
        finfo = torch.finfo(dst_dtype)
        sgl_per_token_group_quant_fp8(x, out_q, out_s, group_size, eps, float(finfo.min), float(finfo.max), False)

    # Match sgl_kernel's test strategy: use Triton reference to avoid subtle fp8/int8
    # cast/rounding differences across implementations.
    if dst_dtype == torch.int8:
        finfo = torch.iinfo(torch.int8)
        qmax = float(finfo.max)
        # Note: sgl_kernel's Triton reference clamps to [-qmax, qmax]. This should still agree
        # with the CUDA kernel because |x * qmax / absmax| <= qmax by construction.
        qmin = -qmax
    else:
        finfo = torch.finfo(dst_dtype)
        qmax = float(finfo.max)
        qmin = float(finfo.min)

    x_q_ref = torch.empty_like(x, device=x.device, dtype=dst_dtype)
    x_s_ref = _alloc_group_scales(x, group_size, column_major_scales, scale_tma_aligned)

    M = x.numel() // group_size
    BLOCK = triton.next_power_of_2(group_size)
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1
    if column_major_scales:
        _triton_per_token_group_quant_8bit_colmajor[(M,)](
            x,
            x_q_ref,
            x_s_ref,
            group_size,
            x.shape[1],
            x_s_ref.stride(1),
            eps,
            qmin,
            qmax,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _triton_per_token_group_quant_8bit_rowmajor[(M,)](
            x,
            x_q_ref,
            x_s_ref,
            group_size,
            group_size,
            eps,
            qmin,
            qmax,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    torch.testing.assert_close(out_q.to(torch.float32), x_q_ref.to(torch.float32), rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(out_s.contiguous(), x_s_ref.contiguous(), rtol=1e-3, atol=1e-5)

