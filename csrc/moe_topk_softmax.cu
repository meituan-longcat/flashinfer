// Ported from sgl_kernel/csrc/moe/moe_topk_softmax_kernels.cu
// JIT-only integration for FlashInfer (TVM-FFI).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "tvm_ffi_utils.h"

// CUB is used in the original implementation.
#include <cub/block/block_reduce.cuh>
#include <cub/util_type.cuh>

static constexpr int WARP_SIZE = 32;

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

// ========================== Util functions to convert types ==========================
template <typename T>
__device__ float convert_to_float(T x) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(x);
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(x);
  } else if constexpr (std::is_same_v<T, float>) {
    return x;
  } else {
    return static_cast<float>(x);
  }
}

// ====================== Softmax things ===============================
template <typename T, int TPB>
__launch_bounds__(TPB) __global__ void moeSoftmax(const T* input, const bool* finished, float* output, const int num_cols) {
  using BlockReduce = cub::BlockReduce<float, TPB>;
  __shared__ typename BlockReduce::TempStorage tmpStorage;

  __shared__ float normalizing_factor;
  __shared__ float float_max;

  const int thread_row_offset = blockIdx.x * num_cols;

  cub::Sum sum;
  float threadData(-FLT_MAX);

  if ((finished != nullptr) && finished[blockIdx.x]) {
    return;
  }

  for (int ii = threadIdx.x; ii < num_cols; ii += TPB) {
    const int idx = thread_row_offset + ii;
    threadData = max(convert_to_float<T>(input[idx]), threadData);
  }

  const float maxElem = BlockReduce(tmpStorage).Reduce(threadData, cub::Max());

  if (threadIdx.x == 0) {
    float_max = maxElem;
  }
  __syncthreads();

  threadData = 0;

  for (int ii = threadIdx.x; ii < num_cols; ii += TPB) {
    const int idx = thread_row_offset + ii;
    threadData += expf((convert_to_float<T>(input[idx]) - float_max));
  }

  const auto Z = BlockReduce(tmpStorage).Reduce(threadData, sum);

  if (threadIdx.x == 0) {
    normalizing_factor = 1.f / Z;
  }
  __syncthreads();

  for (int ii = threadIdx.x; ii < num_cols; ii += TPB) {
    const int idx = thread_row_offset + ii;
    const float val = expf((convert_to_float<T>(input[idx]) - float_max)) * normalizing_factor;
    output[idx] = val;
  }
}

template <int TPB>
__launch_bounds__(TPB) __global__ void moeTopK(
    const float* inputs_after_softmax,
    const bool* finished,
    float* output,
    int32_t* indices,
    const int num_experts,
    const int k,
    const int start_expert,
    const int end_expert,
    const bool renormalize) {
  using cub_kvp = cub::KeyValuePair<int, float>;
  using BlockReduce = cub::BlockReduce<cub_kvp, TPB>;
  __shared__ typename BlockReduce::TempStorage tmpStorage;

  cub_kvp thread_kvp;
  cub::ArgMax arg_max;

  const int block_row = blockIdx.x;

  const bool row_is_active = finished ? !finished[block_row] : true;
  const int thread_read_offset = blockIdx.x * num_experts;
  float row_sum_for_renormalize = 0;
  for (int k_idx = 0; k_idx < k; ++k_idx) {
    thread_kvp.key = 0;
    thread_kvp.value = -1.f;

    cub_kvp inp_kvp;
    for (int expert = threadIdx.x; expert < num_experts; expert += TPB) {
      const int idx = thread_read_offset + expert;
      inp_kvp.key = expert;
      inp_kvp.value = inputs_after_softmax[idx];

      for (int prior_k = 0; prior_k < k_idx; ++prior_k) {
        const int prior_winning_expert = indices[k * block_row + prior_k];
        if (prior_winning_expert == expert) {
          inp_kvp = thread_kvp;
        }
      }

      thread_kvp = arg_max(inp_kvp, thread_kvp);
    }

    const cub_kvp result_kvp = BlockReduce(tmpStorage).Reduce(thread_kvp, arg_max);
    if (threadIdx.x == 0) {
      const int expert = result_kvp.key;
      const bool node_uses_expert = expert >= start_expert && expert < end_expert;
      const bool should_process_row = row_is_active && node_uses_expert;

      const int idx = k * block_row + k_idx;
      output[idx] = result_kvp.value;
      indices[idx] = should_process_row ? (expert - start_expert) : num_experts;
      row_sum_for_renormalize += result_kvp.value;
    }
    __syncthreads();
  }

  if (renormalize && threadIdx.x == 0) {
    float inv = 1.f / row_sum_for_renormalize;
    for (int k_idx = 0; k_idx < k; ++k_idx) {
      const int idx = k * block_row + k_idx;
      output[idx] = output[idx] * inv;
    }
  }
}

// ====================== TopK softmax (fast path) ===============================
template <typename T, int VPT, int NUM_EXPERTS, int WARPS_PER_CTA, int BYTES_PER_LDG>
__launch_bounds__(WARPS_PER_CTA* WARP_SIZE) __global__ void topkGatingSoftmax(
    const T* input,
    const bool* finished,
    float* output,
    const int num_rows,
    int32_t* indices,
    const int k,
    const int start_expert,
    const int end_expert,
    const bool renormalize) {
  static_assert(VPT == (VPT & -VPT), "VPT must be power of 2");
  static_assert(NUM_EXPERTS == (NUM_EXPERTS & -NUM_EXPERTS), "NUM_EXPERTS must be power of 2");
  static_assert(BYTES_PER_LDG == (BYTES_PER_LDG & -BYTES_PER_LDG), "BYTES_PER_LDG must be power of 2");
  static_assert(BYTES_PER_LDG <= 16, "BYTES_PER_LDG must be leq 16");

  static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(T);
  static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
  static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
  static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;

  int warp_id = threadIdx.x / WARP_SIZE;
  int lane_id = threadIdx.x % WARP_SIZE;

  int row = (blockIdx.x * WARPS_PER_CTA + warp_id);
  if (row >= num_rows) return;
  if ((finished != nullptr) && finished[row]) return;

  // Each warp handles one row (experts).
  int thread_row_group = lane_id / THREADS_PER_ROW;
  int thread_group_idx = lane_id % THREADS_PER_ROW;
  int thread_read_offset = row * ELTS_PER_ROW + thread_group_idx * VPT;

  // Load
  float vals[VPT];
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii) {
    vals[ii] = convert_to_float<T>(input[thread_read_offset + ii]);
  }

  // Max
  float local_max = -FLT_MAX;
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii) local_max = fmaxf(local_max, vals[ii]);

  // Reduce max across THREADS_PER_ROW lanes in the warp.
  for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
    float other = __shfl_xor_sync(0xFFFFFFFF, local_max, mask, THREADS_PER_ROW);
    local_max = fmaxf(local_max, other);
  }

  // Exp and sum
  float local_sum = 0.f;
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii) {
    vals[ii] = expf(vals[ii] - local_max);
    local_sum += vals[ii];
  }
  for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
    float other = __shfl_xor_sync(0xFFFFFFFF, local_sum, mask, THREADS_PER_ROW);
    local_sum += other;
  }
  float inv_sum = 1.f / local_sum;

  // Normalize: now vals are probabilities
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii) vals[ii] *= inv_sum;

  // TopK selection (simple k iterations with warp reduction). This matches original semantics.
  float row_sum_for_renorm = 0.f;
  for (int k_idx = 0; k_idx < k; ++k_idx) {
    float max_val = -1.f;
    int max_expert = 0;

#pragma unroll
    for (int ii = 0; ii < VPT; ++ii) {
      float v = vals[ii];
      int expert = thread_group_idx * VPT + ii;
      // exclude already selected experts for this row
      bool excluded = false;
      for (int prior_k = 0; prior_k < k_idx; ++prior_k) {
        int prior = indices[row * k + prior_k];
        if (prior == expert) {
          excluded = true;
          break;
        }
      }
      if (!excluded && v > max_val) {
        max_val = v;
        max_expert = expert;
      }
    }

    // Reduce max across group
    for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
      float other_val = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, THREADS_PER_ROW);
      int other_expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, THREADS_PER_ROW);
      if (other_val > max_val || (other_val == max_val && other_expert < max_expert)) {
        max_val = other_val;
        max_expert = other_expert;
      }
    }

    if (thread_group_idx == 0) {
      int idx = row * k + k_idx;
      output[idx] = max_val;
      // expert parallel not used here: start_expert=0, end_expert=num_experts in sgl wrapper
      indices[idx] = (max_expert >= start_expert && max_expert < end_expert) ? (max_expert - start_expert) : NUM_EXPERTS;
      row_sum_for_renorm += max_val;
    }
    __syncwarp();
  }

  if (renormalize && thread_group_idx == 0) {
    float inv = 1.f / row_sum_for_renorm;
    for (int k_idx = 0; k_idx < k; ++k_idx) {
      int idx = row * k + k_idx;
      output[idx] *= inv;
    }
  }
}

template <typename T>
void topkGatingSoftmaxKernelLauncher(
    const T* gating_output,
    float* topk_weights,
    int32_t* topk_indices,
    float* softmax_workspace,
    int num_tokens,
    int num_experts,
    int topk,
    bool renormalize,
    cudaStream_t stream) {
  // Fast path only supports power-of-2 experts <= 256, otherwise fallback.
  const bool is_pow_2 = (num_experts != 0) && ((num_experts & (num_experts - 1)) == 0);

  if (is_pow_2 && num_experts <= 256) {
    constexpr int WARPS_PER_TB = 4;
    dim3 grid((num_tokens + WARPS_PER_TB - 1) / WARPS_PER_TB);
    dim3 block(WARPS_PER_TB * WARP_SIZE);
    switch (num_experts) {
      case 1:
        topkGatingSoftmax<T, 1, 1, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 2:
        topkGatingSoftmax<T, 1, 2, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 4:
        topkGatingSoftmax<T, 1, 4, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 8:
        topkGatingSoftmax<T, 1, 8, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 16:
        topkGatingSoftmax<T, 1, 16, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 32:
        topkGatingSoftmax<T, 1, 32, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 64:
        topkGatingSoftmax<T, 2, 64, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 128:
        topkGatingSoftmax<T, 4, 128, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      case 256:
        topkGatingSoftmax<T, 8, 256, WARPS_PER_TB, 16><<<grid, block, 0, stream>>>(
            gating_output, nullptr, topk_weights, num_tokens, topk_indices, topk, 0, num_experts, renormalize);
        return;
      default:
        break;
    }
  }

  // Fallback: full softmax then topk using CUB.
  TVM_FFI_ICHECK(softmax_workspace != nullptr)
      << "softmax_workspace must be provided for fallback path";
  static constexpr int TPB = 256;
  moeSoftmax<T, TPB><<<num_tokens, TPB, 0, stream>>>(gating_output, nullptr, softmax_workspace, num_experts);
  moeTopK<TPB><<<num_tokens, TPB, 0, stream>>>(
      softmax_workspace, nullptr, topk_weights, topk_indices, num_experts, topk, 0, num_experts, renormalize);
}

void topk_softmax(TensorView topk_weights, TensorView topk_indices, TensorView gating_output, bool renormalize) {
  // Checks
  CHECK_CUDA(gating_output);
  CHECK_CUDA(topk_weights);
  CHECK_CUDA(topk_indices);
  CHECK_DEVICE(gating_output, topk_weights);
  CHECK_DEVICE(gating_output, topk_indices);

  CHECK_DIM(2, gating_output);
  CHECK_DIM(2, topk_weights);
  CHECK_DIM(2, topk_indices);

  TVM_FFI_ICHECK(
      gating_output.dtype() == dl_float32 || gating_output.dtype() == dl_float16 || gating_output.dtype() == dl_bfloat16)
      << "gating_output must be float32/float16/bfloat16";
  CHECK_INPUT_TYPE(topk_weights, dl_float32);
  CHECK_INPUT_TYPE(topk_indices, dl_int32);

  TVM_FFI_ICHECK_EQ(gating_output.size(0), topk_weights.size(0));
  TVM_FFI_ICHECK_EQ(gating_output.size(0), topk_indices.size(0));
  TVM_FFI_ICHECK_EQ(topk_weights.size(1), topk_indices.size(1));
  TVM_FFI_ICHECK_LE(topk_weights.size(1), gating_output.size(1));

  int num_experts = static_cast<int>(gating_output.size(1));
  int num_tokens = static_cast<int>(gating_output.size(0));
  int topk = static_cast<int>(topk_weights.size(1));

  const bool is_pow_2 = (num_experts != 0) && ((num_experts & (num_experts - 1)) == 0);
  const bool needs_workspace = !is_pow_2 || num_experts > 256;
  int64_t workspace_size = needs_workspace ? static_cast<int64_t>(num_tokens) * num_experts : 0;

  auto device = gating_output.device();
  auto stream = get_stream(device);
  Tensor softmax_workspace = alloc_tensor({workspace_size}, dl_float32, device);
  float* workspace_ptr = workspace_size ? static_cast<float*>(softmax_workspace.data_ptr()) : nullptr;

  if (gating_output.dtype() == dl_float32) {
    topkGatingSoftmaxKernelLauncher<float>(
        static_cast<float*>(gating_output.data_ptr()),
        static_cast<float*>(topk_weights.data_ptr()),
        static_cast<int32_t*>(topk_indices.data_ptr()),
        workspace_ptr,
        num_tokens,
        num_experts,
        topk,
        renormalize,
        stream);
  } else if (gating_output.dtype() == dl_float16) {
    topkGatingSoftmaxKernelLauncher<__half>(
        static_cast<__half*>(gating_output.data_ptr()),
        static_cast<float*>(topk_weights.data_ptr()),
        static_cast<int32_t*>(topk_indices.data_ptr()),
        workspace_ptr,
        num_tokens,
        num_experts,
        topk,
        renormalize,
        stream);
  } else {
    topkGatingSoftmaxKernelLauncher<__nv_bfloat16>(
        static_cast<__nv_bfloat16*>(gating_output.data_ptr()),
        static_cast<float*>(topk_weights.data_ptr()),
        static_cast<int32_t*>(topk_indices.data_ptr()),
        workspace_ptr,
        num_tokens,
        num_experts,
        topk,
        renormalize,
        stream);
  }
}

