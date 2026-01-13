import torch
import flashinfer
import torch.utils.benchmark as benchmark

def pytorch_reference(gating_output, correction_bias, topk, num_real_experts, scale_factor):
    scores = gating_output.softmax(dim=-1)
    scores_for_choice = scores + correction_bias.unsqueeze(0)
    _, topk_indices = torch.topk(scores_for_choice, k=topk, dim=-1, sorted=True)
    topk_weights = scores.gather(1, topk_indices)
    return topk_weights, topk_indices


def run_benchmark():
    device = "cuda"
    topk = 12
    num_experts = 384
    num_real_experts = 256
    scale_factor = 6.0
    dtype = torch.float32
    
    token_counts = [1, 4, 8, 16, 32, 64, 128, 1024, 4096, 16384]
    results = []

    for num_tokens in token_counts:
        gating_output = torch.randn(num_tokens, num_experts, device=device, dtype=dtype)
        correction_bias = torch.randn(num_experts, device=device, dtype=dtype)
        out_indices = torch.empty(num_tokens, topk, device=device, dtype=torch.int32)
        out_weights = torch.empty(num_tokens, topk, device=device, dtype=dtype)

        benchmark_env = {
            'pytorch_reference': pytorch_reference,
            'flashinfer': flashinfer,
            'gating_output': gating_output,
            'correction_bias': correction_bias,
            'out_indices': out_indices,
            'out_weights': out_weights,
            'topk': topk,
            'num_real_experts': num_real_experts,
            'scale_factor': scale_factor
        }

        results.append(benchmark.Timer(
            stmt="pytorch_reference(gating_output, correction_bias, topk, num_real_experts, scale_factor)",
            globals=benchmark_env,
            label="MoE Routing",
            sub_label=f"tokens={num_tokens}",
            description="PyTorch"
        ).blocked_autorange(min_run_time=1))

        results.append(benchmark.Timer(
            stmt="flashinfer.routing_flash(gating_output, correction_bias, out_indices, out_weights, num_real_experts, scale_factor)",
            globals=benchmark_env,
            label="MoE Routing",
            sub_label=f"tokens={num_tokens}",
            description="FlashInfer_Fused"
        ).blocked_autorange(min_run_time=1))

    compare = benchmark.Compare(results)
    print(compare)

if __name__ == "__main__":
    if torch.cuda.is_available():
        run_benchmark()
    else:
        print("CUDA is required for this benchmark.")
