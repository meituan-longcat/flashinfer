#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <cub/cub.cuh>

#include "math.h"
#include "vec_dtypes.cuh"

namespace flashinfer {
namespace routing_flash {

namespace cg = cooperative_groups;

template <int VEC_SIZE, int BLOCK_SIZE>
__device__ void Softmax(float* scores_vec) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage reduce_stroge;
  __shared__ float shared_val;
  float max_score = float(-INFINITY);
  float sum_score = 0.f;

#pragma unroll
  for (int i = 0; i < VEC_SIZE; i++) {
    max_score = scores_vec[i] > max_score ? scores_vec[i] : max_score;
  }
  __syncthreads();
  max_score = BlockReduce(reduce_stroge).Reduce(max_score, cub::Max{});
  if (threadIdx.x == 0) {
    shared_val = max_score;
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < VEC_SIZE; i++) {
    float si = static_cast<float>(scores_vec[i]);
    // float e = expf(si - max_score);
    float e = expf(si - shared_val);
    scores_vec[i] = static_cast<float>(e);
    sum_score += e;
  }
  sum_score = BlockReduce(reduce_stroge).Sum(sum_score);
  if (threadIdx.x == 0) {
    shared_val = sum_score;
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) {
    float si = static_cast<float>(scores_vec[i]) / shared_val;
    scores_vec[i] = static_cast<float>(si);
  }
}

template <int VEC_SIZE, int BLOCK_SIZE>
__global__ void softmax_topk_correction_bias_zero_experts_fuse_kernel(
    float* input, float* correction_bias, int64_t* topk_indices, float* topk_weights, int topk,
    int total_num_tokens, int num_experts, int num_experts_real, float scale, bool renorm) {
  int64_t token_idx = blockIdx.x;
  int64_t token_access_stride = gridDim.x;
  int64_t thread_idx = threadIdx.x;

  __shared__ float s_correction_bias[BLOCK_SIZE * VEC_SIZE];

  const float* bias_ptr = correction_bias + thread_idx * VEC_SIZE;
  vec_t<float, VEC_SIZE> bias_vec;
  bias_vec.load(bias_ptr);
#pragma unroll
  for (int i = 0; i < VEC_SIZE; i++) {
    s_correction_bias[thread_idx * VEC_SIZE + i] = bias_vec[i];
  }
  __syncthreads();

#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;");
#endif

  for (int t_idx = token_idx; t_idx < total_num_tokens; t_idx += token_access_stride) {
    vec_t<float, VEC_SIZE> scores_vec;
    int expert_indices[VEC_SIZE];
    int offset = t_idx * num_experts;
    const float* logits_ptr = input + offset;
    scores_vec.load(logits_ptr + thread_idx * VEC_SIZE);
    Softmax<VEC_SIZE, BLOCK_SIZE>(scores_vec.ptr());
    __syncthreads();

#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      expert_indices[i] = thread_idx * VEC_SIZE + i;
      scores_vec[i] = scores_vec[i] + bias_vec[i];
    }

    __syncthreads();

    using BlockRadixSort = cub::BlockRadixSort<float, BLOCK_SIZE, VEC_SIZE, int>;
    __shared__ typename BlockRadixSort::TempStorage temp_storage;
    BlockRadixSort(temp_storage)
        .SortDescending(reinterpret_cast<float (&)[4]>(scores_vec.data[0]), expert_indices);
    __syncthreads();

    for (int i = 0; i < VEC_SIZE; i++) {
      int expert_id = expert_indices[i];
      scores_vec[i] = scores_vec[i] - s_correction_bias[expert_id];
    }

    if (renorm) {
      float sum_score = 0.f;
      for (int i = 0; i < VEC_SIZE; i++) {
        sum_score += scores_vec[i];
      }
      auto warp = cg::tiled_partition<32>(cg::this_thread_block());
      int warp_idx = warp.meta_group_rank();
      float thread_data = (thread_idx < (topk / VEC_SIZE)) ? sum_score : 0;
      sum_score = cg::reduce(warp, thread_data, cg::plus<float>());
      if (warp_idx == 0) {
        for (int i = 0; i < VEC_SIZE; i++) {
          scores_vec[i] /= (sum_score + 1e-10);
        }
      }
      __syncthreads();
    }
    if (thread_idx * VEC_SIZE < topk) {
      // handle zero expert indices and write back
      for (int i = 0; i < VEC_SIZE; i++) {
        expert_indices[i] = (expert_indices[i] >= num_experts_real) ? -1 : expert_indices[i];
        *(topk_indices + t_idx * topk + thread_idx * VEC_SIZE + i) = static_cast<int64_t>(expert_indices[i]);
      }
#pragma unroll
      for (int i = 0; i < VEC_SIZE; i++) {
        scores_vec[i] = scores_vec[i] * scale;
      }
      scores_vec.store(topk_weights + t_idx * topk + thread_idx * VEC_SIZE);
    }
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
}  // namespace routing_flash
}  // namespace flashinfer
