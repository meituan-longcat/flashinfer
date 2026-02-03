/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Ported from sgl_kernel/csrc/moe/moe_align_kernel.cu.
// Implements moe_align_block_size for MoE token/expert alignment.

#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>

#include "tvm_ffi_utils.h"

using tvm::ffi::Tensor;

#define WARP_SIZE 32
#define VEC_SIZE 4
using Vec = int4;

static inline size_t next_pow2(size_t x) {
  if (x <= 1) return 1;
  // Next power of two
  --x;
  x |= x >> 1;
  x |= x >> 2;
  x |= x >> 4;
  x |= x >> 8;
  x |= x >> 16;
  if constexpr (sizeof(size_t) == 8) {
    x |= x >> 32;
  }
  return x + 1;
}

__host__ __device__ __forceinline__ int32_t ceil_div_i32(int32_t a, int32_t b) {
  return (a + b - 1) / b;
}

template <typename scalar_t>
__global__ void count_and_sort_expert_tokens_kernel(const scalar_t* __restrict__ topk_ids,
                                                    int32_t* __restrict__ sorted_token_ids,
                                                    int32_t* __restrict__ cumsum_buffer, size_t numel) {
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = blockDim.x * gridDim.x;

  for (size_t i = tid; i < numel; i += stride) {
    int32_t expert_id = static_cast<int32_t>(topk_ids[i]) + 1;
    int32_t rank_post_pad = atomicAdd(&cumsum_buffer[expert_id], 1);
    sorted_token_ids[rank_post_pad] = static_cast<int32_t>(i);
  }
}

__device__ __forceinline__ int warp_exclusive_scan(int v, unsigned mask = 0xffffffffu) {
#if defined(__CUDA_ARCH__)
  int original = v;
#pragma unroll
  for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
    int n = __shfl_up_sync(mask, v, offset);
    if ((threadIdx.x & (WARP_SIZE - 1)) >= offset) v += n;
  }
  return v - original;
#else
  // Host compilation pass: this function is never executed, but must be defined
  // so host-side parsing of CUDA kernels succeeds.
  (void)mask;
  return 0;
#endif
}

template <typename scalar_t>
__global__ void moe_align_block_size_kernel(const scalar_t* __restrict__ topk_ids,
                                            int32_t* __restrict__ sorted_token_ids,
                                            int32_t* __restrict__ expert_ids,
                                            int32_t* __restrict__ total_tokens_post_pad,
                                            int32_t num_experts, int32_t block_size, size_t numel,
                                            int32_t* __restrict__ cumsum, bool pad_sorted_token_ids,
                                            const int32_t scan_size) {
  extern __shared__ int32_t smem[];
  int32_t* shared_counts = smem;                  // [num_experts]
  int32_t* prefix = shared_counts + num_experts;  // [num_experts + 1]
  int32_t* scan_buf = prefix + num_experts + 1;   // [scan_size + WARP_SIZE]
  __shared__ int32_t s_total_tokens_post_pad;

  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;

  if (tid < static_cast<size_t>(num_experts)) {
    shared_counts[tid] = 0;
  }
  __syncthreads();

  for (size_t i = tid; i < numel; i += stride) {
    int expert_id = static_cast<int>(topk_ids[i]) + 1;
    atomicAdd(&shared_counts[expert_id], 1);
  }
  __syncthreads();

  int32_t padded_count = 0;
  if (tid < static_cast<size_t>(num_experts)) {
    int32_t count = shared_counts[tid];
    padded_count = ceil_div_i32(count, block_size) * block_size;
    scan_buf[tid] = padded_count;
  }

  // CUDA-only implementation (FlashInfer CUDA JIT).
  // Intra warp prefix sum
  int32_t* warp_sums = scan_buf + scan_size;  // [<= 32]
  const int warp_id = static_cast<int>(tid) / WARP_SIZE;
  const int lane_id = static_cast<int>(tid) & (WARP_SIZE - 1);
  const int num_warps_for_scan = (scan_size + WARP_SIZE - 1) / WARP_SIZE;
  const int warp_sum = warp_exclusive_scan(padded_count) + padded_count;
  if (lane_id == WARP_SIZE - 1) warp_sums[warp_id] = warp_sum;
  __syncthreads();

  // warp0 accumulate all the block's prefix sum
  if (tid < WARP_SIZE) {
    int val = (static_cast<int>(tid) < num_warps_for_scan) ? warp_sums[tid] : 0;
    int incl = warp_exclusive_scan(val) + val;
    warp_sums[tid] = incl;
  }
  __syncthreads();

  // Every thread obtains the whole block's sum
  if (tid == 0) {
    prefix[num_experts] = warp_sums[num_warps_for_scan - 1];
    s_total_tokens_post_pad = prefix[num_experts];
    *total_tokens_post_pad = s_total_tokens_post_pad;
  }
  __syncthreads();

  // Fill 0 to scan_buf extended area (tid >= num_expert)
  if (tid >= static_cast<size_t>(num_experts) && tid < static_cast<size_t>(scan_size))
    scan_buf[tid] = 0;
  __syncthreads();

  // Perform 2 level exclusive-prefix-sum to scan_buf
  int v = (tid < static_cast<size_t>(scan_size)) ? scan_buf[tid] : 0;
  int pre = warp_exclusive_scan(v);
  if (lane_id == WARP_SIZE - 1) warp_sums[warp_id] = pre + v;
  __syncthreads();

  if (warp_id == 0) {
    int val = (lane_id < num_warps_for_scan) ? warp_sums[lane_id] : 0;
    warp_sums[lane_id] = warp_exclusive_scan(val);
  }
  __syncthreads();

  int offset = warp_sums[warp_id];
  if (tid < static_cast<size_t>(scan_size)) scan_buf[tid] = pre + offset;
  __syncthreads();

  // Write prefix[0..num_experts - 1] and cumsum
  if (tid < static_cast<size_t>(num_experts)) prefix[tid] = scan_buf[tid];

  if (tid <= static_cast<size_t>(num_experts)) {
    cumsum[tid] = prefix[tid];
  }

  // fill expert_ids
  const int32_t num_blocks = s_total_tokens_post_pad / block_size;
  for (int32_t i = static_cast<int32_t>(tid); i < num_blocks; i += static_cast<int32_t>(stride)) {
    int32_t block_start = i * block_size;
    int left = 0, right = num_experts;
    while (left < right) {
      int mid = (left + right) >> 1;
      if (prefix[mid] <= block_start) {
        left = mid + 1;
      } else {
        right = mid;
      }
    }
    expert_ids[i] = left - 2;
  }

  if (pad_sorted_token_ids) {
    Vec fill_vec;
    fill_vec.x = fill_vec.y = fill_vec.z = fill_vec.w = static_cast<int32_t>(numel);
    int32_t total_vecs = (s_total_tokens_post_pad + VEC_SIZE - 1) / VEC_SIZE;
    Vec* out_ptr = reinterpret_cast<Vec*>(sorted_token_ids);
    for (int32_t i = static_cast<int32_t>(tid); i < total_vecs; i += static_cast<int32_t>(stride)) {
      out_ptr[i] = fill_vec;
    }
  }
}

template <typename scalar_t>
__global__ void moe_align_block_size_small_batch_expert_kernel(
    const scalar_t* __restrict__ topk_ids, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids, int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts, int32_t block_size, size_t numel, bool pad_sorted_token_ids) {
  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;

  extern __shared__ int32_t shared_mem[];
  int32_t* cumsum = shared_mem;
  int32_t* tokens_cnts = (int32_t*)(shared_mem + num_experts + 1);

  for (int i = 0; i < num_experts; ++i) {
    tokens_cnts[(threadIdx.x + 1) * num_experts + i] = 0;
  }

  for (size_t i = tid; i < numel; i += stride) {
    ++tokens_cnts[(threadIdx.x + 1) * num_experts + static_cast<int32_t>(topk_ids[i]) + 1];
  }

  __syncthreads();

  if (static_cast<int32_t>(threadIdx.x) < num_experts) {
    tokens_cnts[threadIdx.x] = 0;
    for (int i = 1; i <= static_cast<int>(blockDim.x); ++i) {
      tokens_cnts[i * num_experts + threadIdx.x] += tokens_cnts[(i - 1) * num_experts + threadIdx.x];
    }
  }

  __syncthreads();

  if (threadIdx.x == 0) {
    cumsum[0] = 0;
    for (int i = 1; i <= num_experts; ++i) {
      cumsum[i] =
          cumsum[i - 1] + ceil_div_i32(tokens_cnts[blockDim.x * num_experts + i - 1], block_size) * block_size;
    }
    *total_tokens_post_pad = static_cast<int32_t>(cumsum[num_experts]);
  }

  __syncthreads();

  if (static_cast<int32_t>(threadIdx.x) < num_experts) {
    for (int i = cumsum[threadIdx.x]; i < cumsum[threadIdx.x + 1]; i += block_size) {
      expert_ids[i / block_size] = threadIdx.x - 1;
    }
  }

  if (pad_sorted_token_ids) {
    Vec fill_vec;
    fill_vec.x = fill_vec.y = fill_vec.z = fill_vec.w = static_cast<int32_t>(numel);
    int32_t total_vecs = (*total_tokens_post_pad + VEC_SIZE - 1) / VEC_SIZE;
    Vec* out_ptr = reinterpret_cast<Vec*>(sorted_token_ids);
    for (int32_t i = static_cast<int32_t>(tid); i < total_vecs; i += static_cast<int32_t>(stride)) {
      out_ptr[i] = fill_vec;
    }
  }

  __syncthreads();

  for (size_t i = tid; i < numel; i += stride) {
    int32_t expert_id = static_cast<int32_t>(topk_ids[i]) + 1;
    int32_t rank_post_pad = tokens_cnts[threadIdx.x * num_experts + expert_id] + cumsum[expert_id];
    sorted_token_ids[rank_post_pad] = static_cast<int32_t>(i);
    ++tokens_cnts[threadIdx.x * num_experts + expert_id];
  }
}

void moe_align_block_size(TensorView topk_ids, int64_t num_experts, int64_t block_size,
                          TensorView sorted_token_ids, TensorView experts_ids,
                          TensorView num_tokens_post_pad, TensorView cumsum_buffer,
                          bool pad_sorted_token_ids) {
  // Match sgl_kernel behavior: accept non-contiguous `topk_ids` views (e.g. argsort(... )[:, :topk]).
  // We treat `topk_ids` as a flat buffer starting at data_ptr() with length = numel.
  CHECK_CUDA(topk_ids);
  CHECK_INPUT(sorted_token_ids);
  CHECK_INPUT(experts_ids);
  CHECK_INPUT(num_tokens_post_pad);
  CHECK_INPUT(cumsum_buffer);

  TVM_FFI_ICHECK(topk_ids.ndim() == 1 || topk_ids.ndim() == 2) << "topk_ids must be a 1D or 2D tensor";
  CHECK_DIM(1, sorted_token_ids);
  CHECK_DIM(1, experts_ids);
  CHECK_DIM(1, num_tokens_post_pad);
  CHECK_DIM(1, cumsum_buffer);

  TVM_FFI_ICHECK_EQ(sorted_token_ids.dtype(), dl_int32) << "sorted_token_ids must be int32";
  TVM_FFI_ICHECK_EQ(experts_ids.dtype(), dl_int32) << "experts_ids must be int32";
  TVM_FFI_ICHECK_EQ(num_tokens_post_pad.dtype(), dl_int32) << "num_tokens_post_pad must be int32";
  TVM_FFI_ICHECK_EQ(cumsum_buffer.dtype(), dl_int32) << "cumsum_buffer must be int32";
  TVM_FFI_ICHECK_EQ(num_tokens_post_pad.size(0), 1) << "num_tokens_post_pad must be a 1-element tensor";
  TVM_FFI_ICHECK(num_experts > 0) << "num_experts must be positive";
  TVM_FFI_ICHECK(block_size > 0) << "block_size must be positive";
  TVM_FFI_ICHECK_EQ(cumsum_buffer.size(0), num_experts + 1) << "cumsum_buffer length must be num_experts + 1";

  cudaSetDevice(topk_ids.device().device_id);
  const cudaStream_t stream = get_stream(topk_ids.device());

  int threads = 1024;
  threads = ((threads + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;

  const size_t numel = (topk_ids.ndim() == 1)
                           ? static_cast<size_t>(topk_ids.size(0))
                           : static_cast<size_t>(topk_ids.size(0)) * static_cast<size_t>(topk_ids.size(1));

  const bool small_batch_expert_mode = (numel < 1024) && (num_experts <= 64);

  bool ok = DISPATCH_DLPACK_IDTYPE_TO_CTYPE(topk_ids.dtype(), scalar_t, [&] {
    if (small_batch_expert_mode) {
      const int32_t threads_small = std::max(static_cast<int32_t>(num_experts), WARP_SIZE);
      const int32_t shared_mem_size =
          ((threads_small + 1) * static_cast<int32_t>(num_experts) + (static_cast<int32_t>(num_experts) + 1)) *
          static_cast<int32_t>(sizeof(int32_t));

      auto k = moe_align_block_size_small_batch_expert_kernel<scalar_t>;
      k<<<1, threads_small, shared_mem_size, stream>>>(
          static_cast<const scalar_t*>(topk_ids.data_ptr()),
          static_cast<int32_t*>(sorted_token_ids.data_ptr()),
          static_cast<int32_t*>(experts_ids.data_ptr()),
          static_cast<int32_t*>(num_tokens_post_pad.data_ptr()),
          static_cast<int32_t>(num_experts), static_cast<int32_t>(block_size),
          numel, pad_sorted_token_ids);
    } else {
      const size_t scan_size = next_pow2(static_cast<size_t>(num_experts));
      const size_t shared_mem_size =
          (static_cast<size_t>(num_experts) + (static_cast<size_t>(num_experts) + 1) + scan_size + WARP_SIZE) *
          sizeof(int32_t);

      auto align_k = moe_align_block_size_kernel<scalar_t>;
      align_k<<<1, threads, shared_mem_size, stream>>>(
          static_cast<const scalar_t*>(topk_ids.data_ptr()),
          static_cast<int32_t*>(sorted_token_ids.data_ptr()),
          static_cast<int32_t*>(experts_ids.data_ptr()),
          static_cast<int32_t*>(num_tokens_post_pad.data_ptr()),
          static_cast<int32_t>(num_experts), static_cast<int32_t>(block_size),
          numel,
          static_cast<int32_t*>(cumsum_buffer.data_ptr()), pad_sorted_token_ids, static_cast<int32_t>(scan_size));

      const int block_threads = std::min(256, threads);
      const int num_blocks = static_cast<int>((numel + block_threads - 1) / block_threads);
      const int max_blocks = 65535;
      const int actual_blocks = std::min(num_blocks, max_blocks);

      auto sort_k = count_and_sort_expert_tokens_kernel<scalar_t>;
      sort_k<<<actual_blocks, block_threads, 0, stream>>>(
          static_cast<const scalar_t*>(topk_ids.data_ptr()),
          static_cast<int32_t*>(sorted_token_ids.data_ptr()),
          static_cast<int32_t*>(cumsum_buffer.data_ptr()),
          numel);
    }
    return true;
  });

  TVM_FFI_ICHECK(ok) << "moe_align_block_size failed to dispatch topk_ids dtype " << topk_ids.dtype();

  cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "moe_align_block_size kernel launch failed with error: " << cudaGetErrorString(status);
}

