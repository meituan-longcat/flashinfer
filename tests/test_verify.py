import torch
from flashinfer.sampling import verify_chain_greedy
from flashinfer.sampling import chain_speculative_sampling_target_only

def test_verify_chain_greedy():
    for bs in [1, 2, 3, 4, 8, 16, 32, 33, 64, 127]:
        candidates = torch.tensor([[23958,  1266,  9400, 61749] for _ in range(bs)], dtype=torch.int32, device="cuda")
        target_predict = torch.tensor([[ 1266,  9400, 61749,  6620] for _ in range(bs)], dtype=torch.int64, device="cuda")
        predicts = torch.empty_like(target_predict).to(torch.int32)
        accept_index = torch.full(
            (bs, 4), -1, dtype=torch.int32, device="cuda"
        )
        accept_length = torch.empty((bs,), dtype=torch.int32, device="cuda")
        verify_chain_greedy(
            candidates=candidates,
            target_predict=target_predict,
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_length,
            batch_size=bs,
            num_draft_tokens=4
        )

        assert torch.equal(predicts, target_predict.to(torch.int32)), f"{predicts=}"
        assert (accept_length== 3).all()
    print("✅ Deterministic test for VerifyChainGreedy passed!")

def test_chain_speculative_sampling_deterministic():
    for batch_size in [1, 2, 3, 4, 8, 16, 32, 33, 64, 127]:
        num_draft_tokens = 4
        vocab_size = 16
        device = "cuda"
        
        candidates = torch.tensor([[10, 11, 12, 13] for _ in range(batch_size)], dtype=torch.int32, device=device)
        target_probs = torch.zeros((batch_size, num_draft_tokens, vocab_size), device=device)
        target_probs[:, 0, 11] = 0.95  # 概率 > threshold_single (0.9), 必通过
        target_probs[:, 1, 12] = 0.1   # 概率低
        # 重采样概率分布：当 T2 被拒绝时，从 relu(Q-P) 中采样
        # 这里为了结果确定，我们让 vocab 5 的概率最大
        target_probs[:, 1, 5] = 1.0
        
        # 随机数控制
        # 第一个校验 T1 的 coin (对应 idx 0)，第二个校验 T2 的 coin (对应 idx 1)
        uniform_samples = torch.tensor([[0.5, 0.9, 0.5, 0.5] for _ in range(batch_size)], dtype=torch.float32, device=device) 
        
        # 最终重采样使用的 coin (0.1 会落在 vocab 5 的概率区间)
        uniform_samples_final = torch.tensor([0.1] * batch_size, dtype=torch.float32, device=device)

        predicts = torch.zeros(batch_size * num_draft_tokens, dtype=torch.int32, device=device)
        accept_index = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int32, device=device)
        accept_token_num = torch.zeros(batch_size, dtype=torch.int32, device=device)
        draft_probs = torch.zeros_like(target_probs)

        chain_speculative_sampling_target_only(
            predicts, accept_index, accept_token_num,
            candidates, uniform_samples, uniform_samples_final,
            target_probs, draft_probs,
            0.9, 1.0
        )

        expected_acc_num = 1
        expected_predicts = [11, 5, 0, 0]

        expected_accept_index = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int32, device=device)
        for i in range(batch_size):
            expected_accept_index[i, 0] = i * 4
            expected_accept_index[i, 1] = i * 4 + 1

        torch.testing.assert_close(accept_index, expected_accept_index)

        for i in range(batch_size):
            assert accept_token_num[i].item() == expected_acc_num
            torch.testing.assert_close(predicts.reshape(batch_size, num_draft_tokens)[i], torch.tensor(expected_predicts, device=device, dtype=torch.int32))
    print("✅ Deterministic test for ChainSpecTargetOnly passed!")

if __name__ == "__main__":
    test_verify_chain_greedy()
    test_chain_speculative_sampling_deterministic()