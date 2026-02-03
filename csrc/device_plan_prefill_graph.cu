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
// Ported from sgl_kernel/csrc/attention/device_plan.cu.
// Device-side plan for BatchPrefill CUDA-graph use case.

#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>

#include "tvm_ffi_utils.h"

using tvm::ffi::Tensor;

struct PlanParams {
  uint8_t* int_workspace_ptr;
  int32_t* qo_indptr;
  int32_t* kv_indptr;
  int32_t batch_size;
  int32_t max_batch_size;
  int32_t total_num_rows;
  int32_t cta_tile_q;
  int32_t gqa_group_size;
  int32_t total_num_rows_offset;
  int32_t kv_chunk_size_offset;
  int32_t request_indices_offset;
  int32_t qo_tile_indices_offset;
  int32_t kv_tile_indices_offset;
  int32_t merge_indptr_offset;
  int32_t o_indptr_offset;
  int32_t block_valid_mask_offset;
  int32_t padded_batch_size;
};

static inline __device__ int32_t warp_sum(int32_t x) {
  int32_t val = x;
  for (int offset = 16; offset >= 1; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

static inline __device__ int32_t warp_max(int32_t x) {
  int32_t val = x;
  for (int offset = 16; offset > 0; offset >>= 1) {
    int other = __shfl_xor_sync(0xffffffff, val, offset);
    val = max(val, other);
  }
  return val;
}

static inline __device__ int32_t ceil_div_i32(int32_t a, int32_t b) { return (a + b - 1) / b; }

__device__ __forceinline__ void prefix_sum(int32_t* s_data, int32_t bs) {
  int bx = threadIdx.x;
  // Up-Sweep
  for (int stride = 1; stride < bs; stride *= 2) {
    int num_segments = (bs + 2 * stride - 1) / (2 * stride);
    int segments_per_thread = (num_segments + 31) / 32;
    for (int seg = 0; seg < segments_per_thread; seg++) {
      int segment_index = bx + seg * 32;
      if (segment_index < num_segments) {
        int index = (segment_index + 1) * 2 * stride - 1;
        if (index < bs) {
          s_data[index] += s_data[index - stride];
        }
      }
    }
    __syncthreads();
  }

  // Down-Sweep
  for (int stride = bs / 2; stride > 0; stride /= 2) {
    int num_segments = (bs + 2 * stride - 1) / (2 * stride);
    int segments_per_thread = (num_segments + 31) / 32;
    for (int seg = 0; seg < segments_per_thread; seg++) {
      int segment_index = bx + seg * 32;
      if (segment_index < num_segments) {
        int index = (segment_index + 1) * 2 * stride - 1;
        if (index + stride < bs) {
          s_data[index + stride] += s_data[index];
        }
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ int32_t BinarySearchKVChunkSize(const uint32_t batch_size,
                                                           const uint32_t max_batch_size,
                                                           const int32_t* packed_qo_len_arr,
                                                           const int32_t* kv_lens_arr,
                                                           const uint32_t qo_chunk_size,
                                                           const uint32_t min_kv_chunk_size) {
  int32_t max_kv_len = 0;
  for (int i = threadIdx.x; i < static_cast<int>(batch_size); i += 32) {
    max_kv_len = std::max(max_kv_len, kv_lens_arr[i]);
  }
  max_kv_len = warp_max(max_kv_len);
  __syncthreads();

  int32_t low = static_cast<int32_t>(min_kv_chunk_size);
  int32_t high = max_kv_len;
  int32_t min_kv_len = 1;
  while (low < high) {
    const int32_t mid = (low + high) / 2;
    int64_t new_batch_size = 0;
    for (int i = threadIdx.x; i < static_cast<int>(batch_size); i += 32) {
      new_batch_size += static_cast<int64_t>(ceil_div_i32(packed_qo_len_arr[i], static_cast<int32_t>(qo_chunk_size))) *
                        static_cast<int64_t>(
                            ceil_div_i32(std::max(kv_lens_arr[i], min_kv_len), static_cast<int32_t>(mid)));
    }
    new_batch_size = warp_sum(static_cast<int32_t>(new_batch_size));
    __syncthreads();
    if (new_batch_size > max_batch_size) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  return low;
}

__global__ void DeviceGraphPrefillPlan(PlanParams params) {
  int tid = threadIdx.x;
  int batch_size = params.batch_size;
  int max_batch_size = params.max_batch_size;
  int total_num_rows = params.total_num_rows;
  int total_num_rows_offset = params.total_num_rows_offset;
  int gqa_group_size = params.gqa_group_size;
  int cta_tile_q = params.cta_tile_q;
  int kv_chunk_size_offset = params.kv_chunk_size_offset;
  int req_indices_offset = params.request_indices_offset;
  int qo_tile_indices_offset = params.qo_tile_indices_offset;
  int kv_tile_indices_offset = params.kv_tile_indices_offset;
  int32_t* kv_indptr = params.kv_indptr;
  int32_t* qo_indptr = params.qo_indptr;
  uint8_t* int_workspace_ptr = params.int_workspace_ptr;

  extern __shared__ int32_t shared_mem[];
  int32_t* kv_lens = shared_mem;
  int32_t* packed_qo_lens = kv_lens + batch_size;
  int32_t* offsets = packed_qo_lens + batch_size;
  int32_t* num_q_tiles = offsets + params.padded_batch_size;
  int32_t* num_kv_tiles = num_q_tiles + batch_size;
  int32_t* o_indptr = num_kv_tiles + batch_size;

  int32_t* req_indices_ptr = reinterpret_cast<int32_t*>(int_workspace_ptr + req_indices_offset);
  int32_t* qo_tile_indices_ptr = reinterpret_cast<int32_t*>(int_workspace_ptr + qo_tile_indices_offset);
  int32_t* kv_tile_indices_ptr = reinterpret_cast<int32_t*>(int_workspace_ptr + kv_tile_indices_offset);

  for (int i = tid; i < batch_size; i += 32) {
    kv_lens[i] = kv_indptr[i + 1] - kv_indptr[i];
    packed_qo_lens[i] = (qo_indptr[i + 1] - qo_indptr[i]) * gqa_group_size;
  }
  __syncthreads();

  int kv_chunk_size =
      BinarySearchKVChunkSize(batch_size, max_batch_size, packed_qo_lens, kv_lens, cta_tile_q, 128);
  int total_num_tiles_q = ceil_div_i32(total_num_rows * gqa_group_size, cta_tile_q) + batch_size - 1;
  int num_blocks = std::max(total_num_tiles_q, max_batch_size);

  if (threadIdx.x == 0) {
    reinterpret_cast<int32_t*>(int_workspace_ptr + kv_chunk_size_offset)[0] = kv_chunk_size;
    reinterpret_cast<int32_t*>(int_workspace_ptr + total_num_rows_offset)[0] = total_num_rows;
  }
  __syncthreads();

  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(params.padded_batch_size); i += 32) {
    offsets[i] = 0;
  }
  __syncthreads();

  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(batch_size); i += 32) {
    const int packed_qo_len = packed_qo_lens[i];
    const int kv_len = kv_lens[i] > 1 ? kv_lens[i] : 1;
    const int num_tiles_q = ceil_div_i32(packed_qo_len, cta_tile_q);
    const int num_tiles_kv = ceil_div_i32(kv_len, kv_chunk_size);
    offsets[i] = num_tiles_q * num_tiles_kv;
    num_q_tiles[i] = num_tiles_q;
    num_kv_tiles[i] = num_tiles_kv;
  }

  __syncthreads();
  prefix_sum(offsets, params.padded_batch_size);
  __syncthreads();

  int new_batch_size = 0;
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(batch_size); i += 32) {
    uint32_t req_offset = i == 0 ? 0 : offsets[i - 1];
    const uint32_t nqt = num_q_tiles[i];
    const uint32_t nkt = num_kv_tiles[i];
    uint32_t idx = req_offset;
    for (uint32_t q_tile_idx = 0; q_tile_idx < nqt; ++q_tile_idx) {
      for (uint32_t kv_tile_idx = 0; kv_tile_idx < nkt; ++kv_tile_idx) {
        new_batch_size++;
        req_indices_ptr[idx] = static_cast<int32_t>(i);
        qo_tile_indices_ptr[idx] = static_cast<int32_t>(q_tile_idx);
        kv_tile_indices_ptr[idx] = static_cast<int32_t>(kv_tile_idx);
        idx++;
      }
    }
  }
  new_batch_size = warp_sum(new_batch_size);
  __syncthreads();

  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(params.padded_batch_size); i += 32) {
    o_indptr[i] = 0;
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(batch_size); i += 32) {
    int qo_len = packed_qo_lens[i] / gqa_group_size;
    o_indptr[i] = qo_len * num_kv_tiles[i];
  }
  __syncthreads();
  prefix_sum(o_indptr, params.padded_batch_size);
  __syncthreads();

  reinterpret_cast<int32_t*>(int_workspace_ptr + params.o_indptr_offset)[0] = 0;
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(batch_size); i += 32) {
    reinterpret_cast<int32_t*>(int_workspace_ptr + params.o_indptr_offset)[i + 1] = o_indptr[i];
  }

  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_blocks); i += 32) {
    int_workspace_ptr[params.block_valid_mask_offset + i] = i < static_cast<uint32_t>(new_batch_size);
  }

  if (threadIdx.x == 0) {
    int32_t* merge_indptr = reinterpret_cast<int32_t*>(int_workspace_ptr + params.merge_indptr_offset);
    merge_indptr[0] = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(batch_size); i++) {
      int qo_len = packed_qo_lens[i] / gqa_group_size;
      for (uint32_t row = 0; row < static_cast<uint32_t>(qo_len); ++row) {
        merge_indptr[row + 1] = merge_indptr[row] + num_kv_tiles[i];
      }
      merge_indptr += qo_len;
    }
  }
}

static inline int32_t next_power_of_2(int32_t n) {
  int32_t res = 1;
  while (res < n) res <<= 1;
  return res;
}

void run_device_plan_prefill_graph(TensorView plan_info, TensorView int_workspace_buffer, TensorView qo_indptr,
                                  TensorView kv_indptr, int64_t batch_size, int64_t num_kv_heads,
                                  int64_t gqa_group_size) {
  CHECK_CPU(plan_info);
  TVM_FFI_ICHECK_EQ(plan_info.size(0), 15) << "plan_info must have 15 elements";
  CHECK_CUDA(int_workspace_buffer);
  CHECK_CUDA(qo_indptr);
  CHECK_CUDA(kv_indptr);

  TVM_FFI_ICHECK_EQ(int_workspace_buffer.dtype(), dl_uint8) << "int_workspace_buffer must be uint8";
  TVM_FFI_ICHECK_EQ(qo_indptr.dtype(), dl_int32) << "qo_indptr must be int32";
  TVM_FFI_ICHECK_EQ(kv_indptr.dtype(), dl_int32) << "kv_indptr must be int32";

  // plan_info is an int array on CPU (allow int32 or int64)
  auto get_plan_i32 = [&](int idx) -> int32_t {
    if (plan_info.dtype() == dl_int32) {
      return static_cast<const int32_t*>(plan_info.data_ptr())[idx];
    } else if (plan_info.dtype() == dl_int64) {
      return static_cast<int32_t>(static_cast<const int64_t*>(plan_info.data_ptr())[idx]);
    } else {
      TVM_FFI_ICHECK(false) << "plan_info must be int32 or int64";
      return 0;
    }
  };

  int num_sm = 0;
  int dev_id = 0;
  cudaGetDevice(&dev_id);
  cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev_id);
  int num_blocks_per_sm = 2;
  int max_grid_size = num_blocks_per_sm * num_sm;
  uint32_t max_batch_size = static_cast<uint32_t>(max_grid_size / num_kv_heads);

  PlanParams params;
  params.int_workspace_ptr = static_cast<uint8_t*>(int_workspace_buffer.data_ptr());
  params.batch_size = static_cast<int32_t>(batch_size);
  params.gqa_group_size = static_cast<int32_t>(gqa_group_size);
  params.max_batch_size = static_cast<int32_t>(max_batch_size);
  params.qo_indptr = static_cast<int32_t*>(qo_indptr.data_ptr());
  params.kv_indptr = static_cast<int32_t*>(kv_indptr.data_ptr());
  params.total_num_rows = get_plan_i32(1);
  params.total_num_rows_offset = get_plan_i32(2);
  params.cta_tile_q = get_plan_i32(3);
  params.request_indices_offset = get_plan_i32(4);
  params.qo_tile_indices_offset = get_plan_i32(5);
  params.kv_tile_indices_offset = get_plan_i32(6);
  params.merge_indptr_offset = get_plan_i32(7);
  params.o_indptr_offset = get_plan_i32(8);
  params.kv_chunk_size_offset = get_plan_i32(9);
  params.block_valid_mask_offset = get_plan_i32(12);
  params.padded_batch_size = next_power_of_2(static_cast<int32_t>(batch_size));

  int64_t smem_size = sizeof(int32_t) * (params.batch_size * 4 + params.padded_batch_size * 2);
  cudaSetDevice(int_workspace_buffer.device().device_id);
  const cudaStream_t stream = get_current_stream();
  DeviceGraphPrefillPlan<<<1, 32, smem_size, stream>>>(params);
  cudaError_t st = cudaGetLastError();
  TVM_FFI_ICHECK(st == cudaSuccess) << "DeviceGraphPrefillPlan failed: " << cudaGetErrorString(st);
}

