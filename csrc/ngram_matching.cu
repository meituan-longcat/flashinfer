// Ported from sgl_kernel/csrc/speculative/ngram_matching.cu
// JIT-only integration for FlashInfer (TVM-FFI).

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "tvm_ffi_utils.h"

// CUDA kernel for n-gram matching
// Each block processes one sequence
__global__ void ngram_matching_kernel(
    int32_t* context_tokens,              // [batch_size, max_context_len]
    int32_t* context_lens,                // [batch_size]
    const int32_t* verified_tokens,       // [batch_size * draft_token_num]
    const int32_t* accept_lengths,        // [batch_size]
    int32_t* draft_tokens_output,         // [batch_size, draft_token_num-1]
    const int32_t ngram_min_n,
    const int32_t ngram_max_n,
    const int32_t batch_size,
    const int32_t draft_token_num,
    const int32_t max_context_len) {
  const int seq_id = blockIdx.x;
  if (seq_id >= batch_size) return;

  const int tid = threadIdx.x;
  const int block_size = blockDim.x;

  extern __shared__ int32_t shared_mem[];
  int32_t* s_context_len_ptr = &shared_mem[0];      // [1]
  int32_t* s_best_match_pos_ptr = &shared_mem[1];  // [1]

  const int accept_len = accept_lengths[seq_id];
  const int global_offset = seq_id * max_context_len;
  int32_t* cur_context_tokens = &context_tokens[global_offset];

  // Clear output buffer
  const int fixed_draft_len = draft_token_num - 1;
  const int draft_output_offset = seq_id * fixed_draft_len;
  for (int i = tid; i < fixed_draft_len; i += block_size) {
    draft_tokens_output[draft_output_offset + i] = 0;
  }

  __syncthreads();

  // Initialize shared vars and update context with verified tokens
  if (tid == 0) {
    *s_best_match_pos_ptr = INT_MAX;
    int context_len = context_lens[seq_id];
    if (accept_len > 0 && context_len + accept_len <= max_context_len) {
      for (int j = 0; j < accept_len; j++) {
        const int token_idx = seq_id * draft_token_num + j;
        cur_context_tokens[context_len + j] = verified_tokens[token_idx];
      }
      context_len += accept_len;
    }
    *s_context_len_ptr = context_len;
  }
  __syncthreads();

  const int context_len = *s_context_len_ptr;

  // Strategy: Find the leftmost match with the largest n.
  if (context_len >= ngram_min_n) {
    for (int n = min(ngram_max_n, context_len); n >= ngram_min_n; n--) {
      const int suffix_start = context_len - n;
      const int search_range = context_len - n;

      for (int pos = tid; pos < search_range; pos += block_size) {
        bool match = true;
        for (int k = 0; k < n; k++) {
          const int ctx_idx1 = pos + k;
          const int ctx_idx2 = suffix_start + k;
          if (cur_context_tokens[ctx_idx1] != cur_context_tokens[ctx_idx2]) {
            match = false;
            break;
          }
        }

        if (match) {
          atomicMin(s_best_match_pos_ptr, pos);
        }
      }
      __syncthreads();

      if (*s_best_match_pos_ptr < INT_MAX) {
        if (tid == 0) {
          const int pos = *s_best_match_pos_ptr;
          const int max_draft = min(fixed_draft_len, context_len - pos - n);
          for (int j = 0; j < max_draft; j++) {
            const int ctx_idx = pos + n + j;
            const int out_idx = seq_id * fixed_draft_len + j;
            draft_tokens_output[out_idx] = cur_context_tokens[ctx_idx];
          }
        }
        return;
      }

      __syncthreads();
    }
  }
}

void ngram_matching(
    TensorView context_tokens,       // [>=batch_size, max_context_len]
    TensorView context_lens,         // [>=batch_size]
    TensorView verified_tokens,      // [>=batch_size * draft_token_num]
    TensorView accept_lengths,       // [>=batch_size]
    TensorView draft_tokens_output,  // [>=batch_size, draft_token_num-1]
    int64_t ngram_min_n,
    int64_t ngram_max_n,
    int64_t batch_size,
    int64_t draft_token_num,
    int64_t max_context_len) {
  CHECK_CUDA(context_tokens);
  CHECK_CUDA(context_lens);
  CHECK_CUDA(verified_tokens);
  CHECK_CUDA(accept_lengths);
  CHECK_CUDA(draft_tokens_output);

  CHECK_DEVICE(context_tokens, context_lens);
  CHECK_DEVICE(context_tokens, verified_tokens);
  CHECK_DEVICE(context_tokens, accept_lengths);
  CHECK_DEVICE(context_tokens, draft_tokens_output);

  CHECK_INPUT_TYPE(context_tokens, dl_int32);
  CHECK_INPUT_TYPE(context_lens, dl_int32);
  CHECK_INPUT_TYPE(verified_tokens, dl_int32);
  CHECK_INPUT_TYPE(accept_lengths, dl_int32);
  CHECK_INPUT_TYPE(draft_tokens_output, dl_int32);

  CHECK_DIM(2, context_tokens);
  CHECK_DIM(1, context_lens);
  CHECK_DIM(1, verified_tokens);
  CHECK_DIM(1, accept_lengths);
  CHECK_DIM(2, draft_tokens_output);

  TVM_FFI_ICHECK_GE(context_tokens.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(context_tokens.size(1), max_context_len);
  TVM_FFI_ICHECK_GE(context_lens.size(0), batch_size);
  TVM_FFI_ICHECK_GE(accept_lengths.size(0), batch_size);
  TVM_FFI_ICHECK_GE(verified_tokens.size(0), batch_size * draft_token_num);
  TVM_FFI_ICHECK_GE(draft_tokens_output.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(draft_tokens_output.size(1), draft_token_num - 1);

  const int threads_per_block = 256;
  const int num_blocks = static_cast<int>(batch_size);
  const size_t shared_mem_size = 2 * sizeof(int32_t);

  auto device = context_tokens.device();
  cudaStream_t stream = get_stream(device);

  ngram_matching_kernel<<<num_blocks, threads_per_block, shared_mem_size, stream>>>(
      static_cast<int32_t*>(context_tokens.data_ptr()),
      static_cast<int32_t*>(context_lens.data_ptr()),
      static_cast<int32_t*>(verified_tokens.data_ptr()),
      static_cast<int32_t*>(accept_lengths.data_ptr()),
      static_cast<int32_t*>(draft_tokens_output.data_ptr()),
      static_cast<int32_t>(ngram_min_n),
      static_cast<int32_t>(ngram_max_n),
      static_cast<int32_t>(batch_size),
      static_cast<int32_t>(draft_token_num),
      static_cast<int32_t>(max_context_len));

  {
    cudaError_t status = cudaGetLastError();
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "ngram_matching kernel launch failed: " << cudaGetErrorString(status);
  }
}

