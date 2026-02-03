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
// Ported from sgl_kernel/csrc/elementwise/topk.cu (DeepSeek v3.2 optimized topk=2048).
// Provides two low-level entrypoints:
// - fast_topk(score -> indices)
// - fast_topk_transform_fused(score -> dst_page_table using src_page_table)

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::Tensor;
using tvm::ffi::Optional;

#ifndef C10_LIKELY
#define C10_LIKELY(x) (x)
#endif

namespace {

constexpr int TopK = 2048;
constexpr int kThreadsPerBlock = 1024;
constexpr size_t kSmem = 32 * 1024 * sizeof(uint32_t);  // 128KB

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B] or nullptr
  int32_t* __restrict__ indices;           // [B, TopK]
  int32_t* __restrict__ lengths;           // [B]
  int64_t input_stride;
};

__device__ void naive_topk_cuda(const float* __restrict__ score, int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < TopK; i += kThreadsPerBlock) {
    indice[i] = (i < length) ? i : -1;
  }
}

__device__ void naive_topk_transform(const float* __restrict__ /*score*/, int32_t length,
                                     int32_t* __restrict__ dst_page_table,
                                     const int32_t* __restrict__ src_page_table) {
  const auto tid = threadIdx.x;
  for (auto i = tid; i < TopK; i += kThreadsPerBlock) {
    dst_page_table[i] = (i < length) ? src_page_table[i] : -1;
  }
}

__device__ __forceinline__ auto convert_to_uint8(float x) -> uint8_t {
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h);
  uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ void fast_topk_cuda_tl(const float* __restrict__ input, int* __restrict__ index, int row_start,
                                  int length) {
  // An optimized topk kernel copied from tilelang kernel
  // We assume length > TopK here, or it will crash
  int topk = TopK;
  constexpr auto BLOCK_SIZE = 1024;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmem / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (C10_LIKELY(tx < RADIX)) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto threshold_bin = s_threshold_bin_id;
  topk -= s_histogram[threshold_bin + 1];

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        // fuse the histogram computation here
        if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin32 = convert_to_uint32(raw_input);
          const auto sub_bin = (bin32 >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    // clip here to prevent overflow
    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < int(SMEM_INPUT_SIZE)) ? _raw_num_input : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin2 = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin2 + 1];

    if (topk == 0) {
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
        if (bin > threshold_bin2) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto raw_input = input[idx + row_start];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin2) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin2) {
          if (round == 3) {
            const auto pos = ::atomicAdd(&s_last_remain, -1);
            if (pos > 0) {
              index[TopK - pos] = idx;
            }
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
              // fuse the histogram computation here
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin32 = convert_to_uint32(raw_input);
              const auto sub_bin = (bin32 >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(kThreadsPerBlock) void topk_kernel(const FastTopKParams params) {
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = params.row_starts == nullptr ? 0 : params.row_starts[bid];
  const auto length = params.lengths[bid];
  const auto indice = params.indices + bid * TopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= TopK) {
    return naive_topk_cuda(score, indice, length);
  } else {
    return fast_topk_cuda_tl(score, reinterpret_cast<int*>(indice), row_start, length);
  }
}

__global__ __launch_bounds__(kThreadsPerBlock) void topk_transform_decode_kernel(
    const FastTopKParams params, int32_t* __restrict__ dst_page_table, const int32_t* __restrict__ src_page_table,
    const int64_t src_stride) {
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto row_start = 0;
  const auto length = params.lengths[bid];
  const auto src_page_entry = src_page_table + bid * src_stride;
  const auto dst_page_entry = dst_page_table + bid * TopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= TopK) {
    return naive_topk_transform(score, length, dst_page_entry, src_page_entry);
  } else {
    __shared__ int s_indices[TopK];
    fast_topk_cuda_tl(score, s_indices, row_start, length);
    static_assert(TopK % kThreadsPerBlock == 0);
    static_assert(TopK / kThreadsPerBlock == 2);
    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];
    dst_page_entry[idx_0] = src_page_entry[pos_0];
    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];
    dst_page_entry[idx_1] = src_page_entry[pos_1];
  }
}

__global__ __launch_bounds__(kThreadsPerBlock) void topk_transform_prefill_kernel(
    const FastTopKParams params, int32_t* __restrict__ dst_page_table, const int32_t* __restrict__ src_page_table,
    const int64_t src_stride, const int32_t* __restrict__ cu_seqlens_q, const int64_t prefill_bs) {
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto length = params.lengths[bid];
  const auto row_start = params.row_starts == nullptr ? 0 : params.row_starts[bid];
  const auto dst_page_entry = dst_page_table + bid * TopK;
  const auto score = params.input + bid * params.input_stride;

  __shared__ const int32_t* s_src_page_entry;
  if (C10_LIKELY(prefill_bs <= kThreadsPerBlock)) {
    if (tid < prefill_bs) {
      if (bid >= static_cast<uint64_t>(cu_seqlens_q[tid]) && bid < static_cast<uint64_t>(cu_seqlens_q[tid + 1])) {
        s_src_page_entry = src_page_table + tid * src_stride;
      }
    }
  } else {
    for (int64_t i = tid; i < prefill_bs; i += kThreadsPerBlock) {
      if (bid >= static_cast<uint64_t>(cu_seqlens_q[i]) && bid < static_cast<uint64_t>(cu_seqlens_q[i + 1])) {
        s_src_page_entry = src_page_table + i * src_stride;
      }
    }
  }
  __syncthreads();
  const auto src_page_entry = s_src_page_entry;

  if (length <= TopK) {
    return naive_topk_transform(score, length, dst_page_entry, src_page_entry);
  } else {
    __shared__ int s_indices[TopK];
    fast_topk_cuda_tl(score, s_indices, row_start, length);
    static_assert(TopK % kThreadsPerBlock == 0);
    static_assert(TopK / kThreadsPerBlock == 2);
    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];
    dst_page_entry[idx_0] = src_page_entry[pos_0];
    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];
    dst_page_entry[idx_1] = src_page_entry[pos_1];
  }
}

inline FastTopKParams get_params_impl(TensorView score, TensorView lengths, const int32_t* row_starts_ptr,
                                      TensorView indices) {
  const auto B = score.size(0);
  TVM_FFI_ICHECK_EQ(score.ndim(), 2) << "score must be 2D";
  TVM_FFI_ICHECK_EQ(score.stride(1), 1) << "score must be contiguous on last dim";
  TVM_FFI_ICHECK_EQ(score.dtype(), dl_float32) << "score must be float32";

  TVM_FFI_ICHECK_EQ(lengths.ndim(), 1) << "lengths must be 1D";
  TVM_FFI_ICHECK_EQ(lengths.dtype(), dl_int32) << "lengths must be int32";
  TVM_FFI_ICHECK_EQ(lengths.size(0), B);

  TVM_FFI_ICHECK_EQ(indices.ndim(), 2) << "indices must be 2D";
  TVM_FFI_ICHECK_EQ(indices.size(0), B);
  TVM_FFI_ICHECK_EQ(indices.size(1), TopK);
  TVM_FFI_ICHECK_EQ(indices.dtype(), dl_int32) << "indices must be int32";

  return FastTopKParams{static_cast<const float*>(score.data_ptr()),
                        row_starts_ptr,
                        static_cast<int32_t*>(indices.data_ptr()),
                        static_cast<int32_t*>(lengths.data_ptr()),
                        score.stride(0)};
}

inline FastTopKParams get_params(TensorView score, TensorView lengths, Optional<TensorView> row_starts_opt,
                                TensorView indices) {
  const auto B = score.size(0);
  const int32_t* row_starts_ptr = nullptr;
  if (row_starts_opt.has_value()) {
    auto rs = row_starts_opt.value();
    TVM_FFI_ICHECK_EQ(rs.ndim(), 1);
    TVM_FFI_ICHECK_EQ(rs.size(0), B);
    TVM_FFI_ICHECK_EQ(rs.dtype(), dl_int32) << "row_starts must be int32";
    row_starts_ptr = static_cast<const int32_t*>(rs.data_ptr());
  }
  return get_params_impl(score, lengths, row_starts_ptr, indices);
}

template <auto* f, size_t max_dynamic_smem>
inline void setup_kernel_smem() {
  cudaError_t r = ::cudaFuncSetAttribute(f, ::cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_smem);
  TVM_FFI_ICHECK(r == cudaSuccess) << "cudaFuncSetAttribute failed: " << ::cudaGetErrorString(r);
}

}  // namespace

void fast_topk(TensorView score, TensorView indices, TensorView lengths, Optional<TensorView> row_starts_opt) {
  CHECK_CUDA(score);   // score: float32
  CHECK_CUDA(indices);
  CHECK_CUDA(lengths);
  if (row_starts_opt.has_value()) CHECK_CUDA(row_starts_opt.value());
  CHECK_DEVICE(indices, score);
  CHECK_DEVICE(lengths, score);
  if (row_starts_opt.has_value()) CHECK_DEVICE(row_starts_opt.value(), score);

  const auto params = get_params(score, lengths, row_starts_opt, indices);
  const auto B = score.size(0);

  cudaSetDevice(score.device().device_id);
  const cudaStream_t stream = get_stream(score.device());
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};
  setup_kernel_smem<topk_kernel, kSmem>();
  topk_kernel<<<grid, block, kSmem, stream>>>(params);
  const auto result = cudaGetLastError();
  TVM_FFI_ICHECK(result == cudaSuccess) << "topk kernel failed: " << ::cudaGetErrorString(result);
}

void fast_topk_no_row_starts(TensorView score, TensorView indices, TensorView lengths) {
  CHECK_CUDA(score);   // score: float32
  CHECK_CUDA(indices);
  CHECK_CUDA(lengths);
  CHECK_DEVICE(indices, score);
  CHECK_DEVICE(lengths, score);

  const auto params = get_params_impl(score, lengths, /*row_starts_ptr=*/nullptr, indices);
  const auto B = score.size(0);

  cudaSetDevice(score.device().device_id);
  const cudaStream_t stream = get_stream(score.device());
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};
  setup_kernel_smem<topk_kernel, kSmem>();
  topk_kernel<<<grid, block, kSmem, stream>>>(params);
  const auto result = cudaGetLastError();
  TVM_FFI_ICHECK(result == cudaSuccess) << "topk kernel failed: " << ::cudaGetErrorString(result);
}

void fast_topk_transform_fused(TensorView score, TensorView lengths, TensorView dst_page_table, TensorView src_page_table,
                              TensorView cu_seqlens_q, Optional<TensorView> row_starts_opt) {
  CHECK_CUDA(score);
  CHECK_CUDA(lengths);
  CHECK_CUDA(dst_page_table);
  CHECK_CUDA(src_page_table);
  CHECK_CUDA(cu_seqlens_q);
  if (row_starts_opt.has_value()) CHECK_CUDA(row_starts_opt.value());

  CHECK_DEVICE(lengths, score);
  CHECK_DEVICE(dst_page_table, score);
  CHECK_DEVICE(src_page_table, score);
  CHECK_DEVICE(cu_seqlens_q, score);
  if (row_starts_opt.has_value()) CHECK_DEVICE(row_starts_opt.value(), score);

  TVM_FFI_ICHECK_EQ(dst_page_table.dtype(), dl_int32) << "dst_page_table must be int32";
  TVM_FFI_ICHECK_EQ(src_page_table.dtype(), dl_int32) << "src_page_table must be int32";
  TVM_FFI_ICHECK_EQ(cu_seqlens_q.dtype(), dl_int32) << "cu_seqlens_q must be int32";
  TVM_FFI_ICHECK_EQ(dst_page_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(src_page_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(src_page_table.stride(1), 1) << "src_page_table must be contiguous on last dim";
  TVM_FFI_ICHECK_EQ(cu_seqlens_q.ndim(), 1);

  const auto B = score.size(0);
  const auto prefill_bs = static_cast<int64_t>(cu_seqlens_q.size(0) - 1);
  TVM_FFI_ICHECK_EQ(dst_page_table.size(0), B);
  TVM_FFI_ICHECK_EQ(dst_page_table.size(1), TopK);
  TVM_FFI_ICHECK_EQ(src_page_table.size(0), prefill_bs);
  TVM_FFI_ICHECK(prefill_bs <= B);

  // We don't use output indices, so pass a dummy tensor view with correct shape/dtype.
  // The kernels only read params.lengths/input/row_starts/input_stride.
  // We'll reuse dst_page_table as placeholder indices pointer (not used by transform kernels).
  const auto dummy_indices = dst_page_table;
  const auto params = get_params(score, lengths, row_starts_opt, dummy_indices);

  cudaSetDevice(score.device().device_id);
  const cudaStream_t stream = get_stream(score.device());
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};
  const auto src_stride = src_page_table.stride(0);

  const auto is_decode = !row_starts_opt.has_value() && prefill_bs == B;
  if (is_decode) {
    setup_kernel_smem<topk_transform_decode_kernel, kSmem>();
    topk_transform_decode_kernel<<<grid, block, kSmem, stream>>>(
        params, static_cast<int32_t*>(dst_page_table.data_ptr()), static_cast<const int32_t*>(src_page_table.data_ptr()),
        src_stride);
  } else {
    setup_kernel_smem<topk_transform_prefill_kernel, kSmem>();
    topk_transform_prefill_kernel<<<grid, block, kSmem, stream>>>(
        params, static_cast<int32_t*>(dst_page_table.data_ptr()), static_cast<const int32_t*>(src_page_table.data_ptr()),
        src_stride, static_cast<const int32_t*>(cu_seqlens_q.data_ptr()), prefill_bs);
  }

  const auto result = cudaGetLastError();
  TVM_FFI_ICHECK(result == cudaSuccess) << "topk transform kernel failed: " << ::cudaGetErrorString(result);
}

void fast_topk_transform_fused_no_row_starts(
    TensorView score, TensorView lengths, TensorView dst_page_table, TensorView src_page_table, TensorView cu_seqlens_q) {
  CHECK_CUDA(score);
  CHECK_CUDA(lengths);
  CHECK_CUDA(dst_page_table);
  CHECK_CUDA(src_page_table);
  CHECK_CUDA(cu_seqlens_q);

  CHECK_DEVICE(lengths, score);
  CHECK_DEVICE(dst_page_table, score);
  CHECK_DEVICE(src_page_table, score);
  CHECK_DEVICE(cu_seqlens_q, score);

  TVM_FFI_ICHECK_EQ(dst_page_table.dtype(), dl_int32) << "dst_page_table must be int32";
  TVM_FFI_ICHECK_EQ(src_page_table.dtype(), dl_int32) << "src_page_table must be int32";
  TVM_FFI_ICHECK_EQ(cu_seqlens_q.dtype(), dl_int32) << "cu_seqlens_q must be int32";
  TVM_FFI_ICHECK_EQ(dst_page_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(src_page_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(src_page_table.stride(1), 1) << "src_page_table must be contiguous on last dim";
  TVM_FFI_ICHECK_EQ(cu_seqlens_q.ndim(), 1);

  const auto B = score.size(0);
  const auto prefill_bs = static_cast<int64_t>(cu_seqlens_q.size(0) - 1);
  TVM_FFI_ICHECK_EQ(dst_page_table.size(0), B);
  TVM_FFI_ICHECK_EQ(dst_page_table.size(1), TopK);
  TVM_FFI_ICHECK_EQ(src_page_table.size(0), prefill_bs);
  TVM_FFI_ICHECK(prefill_bs <= B);

  // Dummy indices view: only used for shape/dtype checks in get_params_impl.
  const auto dummy_indices = dst_page_table;
  const auto params = get_params_impl(score, lengths, /*row_starts_ptr=*/nullptr, dummy_indices);

  cudaSetDevice(score.device().device_id);
  const cudaStream_t stream = get_stream(score.device());
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};
  const auto src_stride = src_page_table.stride(0);

  // No row_starts and prefill_bs==B => decode path (matches original condition).
  const bool is_decode = (prefill_bs == B);
  if (is_decode) {
    setup_kernel_smem<topk_transform_decode_kernel, kSmem>();
    topk_transform_decode_kernel<<<grid, block, kSmem, stream>>>(
        params, static_cast<int32_t*>(dst_page_table.data_ptr()), static_cast<const int32_t*>(src_page_table.data_ptr()),
        src_stride);
  } else {
    setup_kernel_smem<topk_transform_prefill_kernel, kSmem>();
    topk_transform_prefill_kernel<<<grid, block, kSmem, stream>>>(
        params, static_cast<int32_t*>(dst_page_table.data_ptr()), static_cast<const int32_t*>(src_page_table.data_ptr()),
        src_stride, static_cast<const int32_t*>(cu_seqlens_q.data_ptr()), prefill_bs);
  }

  const auto result = cudaGetLastError();
  TVM_FFI_ICHECK(result == cudaSuccess) << "topk transform kernel failed: " << ::cudaGetErrorString(result);
}

