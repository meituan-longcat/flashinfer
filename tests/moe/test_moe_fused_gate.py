import pytest
import torch

from flashinfer.moe import moe_fused_gate


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_moe_fused_gate_sgl(
    x: torch.Tensor,
    bias: torch.Tensor,
    *,
    num_expert_group: int,
    topk_group: int,
    topk: int,
):
    """
    Reference that matches `sgl_kernel/csrc/moe/moe_fused_gate.cu` (no sglang dependency).

    Key semantics from the CUDA kernel:
    - Compute `sigmoid(x)` (call it `s`).
    - Compute `logits = s + bias` (used ONLY for selecting groups/experts).
    - Split experts into `num_expert_group` contiguous groups, each of size `VPT = num_experts/num_expert_group`.
    - Group score = sum of top-2 `logits` within each group (fixed top2 in kernel).
    - Keep `topk_group` groups with highest group score.
    - Select `topk` experts by `logits` among the kept groups.
    - Output weights are the selected `s` values renormalized to sum=1.
    """
    x = x.to(torch.float32)
    bias = bias.to(torch.float32)
    s = torch.sigmoid(x)
    logits = s + bias

    num_tokens, num_experts = logits.shape
    assert num_experts % num_expert_group == 0
    vpt = num_experts // num_expert_group
    assert vpt >= 2, "kernel uses top-2 within each expert group"

    logits_g = logits.view(num_tokens, num_expert_group, vpt)
    # fixed top2 per group (matches kernel)
    group_score = torch.topk(logits_g, k=2, dim=-1).values.sum(dim=-1)  # [T, G]
    kept_groups = torch.topk(group_score, k=topk_group, dim=-1).indices  # [T, topk_group]

    group_mask = torch.zeros((num_tokens, num_expert_group), device=logits.device, dtype=torch.bool)
    group_mask.scatter_(dim=1, index=kept_groups, value=True)
    group_mask = group_mask.unsqueeze(-1)  # [T, G, 1]

    masked_logits_g = logits_g.masked_fill(~group_mask, float("-inf"))
    masked_logits = masked_logits_g.view(num_tokens, num_experts)

    idx = torch.topk(masked_logits, k=topk, dim=-1).indices.to(torch.int32)
    w = s.gather(dim=-1, index=idx.to(torch.int64))
    w = w / w.sum(dim=-1, keepdim=True)
    return w, idx


@pytest.mark.parametrize("num_tokens", [1, 16, 128, 1024])
@pytest.mark.parametrize("num_experts,num_expert_group,topk_group,topk", [(128, 4, 2, 4), (256, 8, 4, 8)])
def test_moe_fused_gate_matches_reference(num_tokens, num_experts, num_expert_group, topk_group, topk):
    # Match sgl_kernel's supported parameter regimes:
    # - require `num_experts/num_expert_group <= 32` (MAX_VPT in kernel)
    # - grouped selection controlled by (num_expert_group, topk_group)
    torch.manual_seed(0)
    x = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="cuda")
    bias = torch.rand((num_experts,), dtype=torch.float32, device="cuda")

    out, idx = moe_fused_gate(
        x,
        bias,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        topk=topk,
        num_fused_shared_experts=0,
        routed_scaling_factor=0.0,
        apply_routed_scaling_factor_on_output=False,
    )

    ref_out, ref_idx = _ref_moe_fused_gate_sgl(
        x, bias, num_expert_group=num_expert_group, topk_group=topk_group, topk=topk
    )

    # compare as sets per token (order may differ)
    idx_sorted, _ = idx.sort(dim=-1)
    ref_idx_sorted, _ = ref_idx.sort(dim=-1)
    torch.testing.assert_close(idx_sorted, ref_idx_sorted, rtol=0, atol=0)

    out_sorted, _ = out.sort(dim=-1)
    ref_out_sorted, _ = ref_out.sort(dim=-1)
    torch.testing.assert_close(out_sorted, ref_out_sorted, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("num_tokens", [1, 128, 1024])
@pytest.mark.parametrize("num_experts,num_expert_group,topk_group,topk", [(256, 8, 4, 8)])
def test_moe_fused_gate_basic_invariants(num_tokens, num_experts, num_expert_group, topk_group, topk):
    torch.manual_seed(1)
    x = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="cuda")
    bias = torch.rand((num_experts,), dtype=torch.float32, device="cuda")

    out, idx = moe_fused_gate(
        x,
        bias,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        topk=topk,
        num_fused_shared_experts=0,
        routed_scaling_factor=0.0,
        apply_routed_scaling_factor_on_output=False,
    )

    assert out.shape == (num_tokens, topk)
    assert idx.shape == (num_tokens, topk)
    assert out.dtype == torch.float32
    assert idx.dtype == torch.int32
    assert torch.all(idx >= 0) and torch.all(idx < num_experts)
    # Should be normalized (renormalize=True semantics in sgl_kernel)
    torch.testing.assert_close(
        out.sum(dim=-1),
        torch.ones((num_tokens,), device="cuda"),
        rtol=1e-3,
        atol=1e-3,
    )

