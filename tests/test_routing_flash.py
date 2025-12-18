import torch
import flashinfer


def fused_topk_bias(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    device
):
    n_routed_experts = gating_output.shape[-1]
    scores = gating_output.softmax(dim=-1)
    scores_for_choice = scores.view(-1, n_routed_experts) + correction_bias.unsqueeze(0)
    topk_indices = torch.topk(scores_for_choice, k=topk, dim=-1, sorted=True)[1]
    topk_weights = scores.gather(1, topk_indices)
    return topk_weights.to(torch.float32).to(device), topk_indices.to(torch.int32).to(device)

def mock_tensors(num_tokens, num_experts, device, topk):
    torch.manual_seed(42)
    gating_output = torch.randn(
        num_tokens, num_experts, 
        device=device, dtype=torch.float32
    )
    correction_bias = torch.randn(
        num_experts, 
        device=device, dtype=torch.float32
    )
    
    out_indices = torch.empty(
        num_tokens, topk, 
        device=device, dtype=torch.int32
    )
    out_weights = torch.empty(
        num_tokens, topk, 
        device=device, dtype=torch.float32
    )
    return gating_output, correction_bias, out_indices, out_weights

def forward_zero_expert(expert_indices, expert_scales, num_experts_real):
    normal_expert_mask = expert_indices >= num_experts_real
    expert_indices[normal_expert_mask] = -1
    return expert_indices, expert_scales

if __name__ == "__main__":
    topk = 12
    num_experts = 384
    num_real_experts = 256
    scale_factor = 6.0
    for num_tokens in [1, 2, 3, 7, 16, 20, 33, 48, 64, 77, 78, 81, 100, 1024, 1378, 2999, 130172]:
        gating_output, correction_bias, out_indices, out_weights = mock_tensors(num_tokens, num_experts, "cuda", topk)
        input_ = gating_output.clone()
        bias_ = correction_bias.clone()
        ref_topk_weight, ref_topk_indices = fused_topk_bias(gating_output, correction_bias, topk, "cuda")
        ref_topk_indices, ref_topk_weight = forward_zero_expert(ref_topk_indices, ref_topk_weight, num_real_experts)
        ref_topk_weight *= scale_factor
        flashinfer.routing_flash(input_, bias_, out_indices, out_weights, num_real_experts, scale_factor)
        torch.testing.assert_close(ref_topk_weight, out_weights, rtol=1e-3, atol=8e-2)
        torch.testing.assert_close(ref_topk_indices, out_indices)
        print(f"Test of num_tokens: {num_tokens} num_experts: {num_experts} topk: {topk} passed!")

