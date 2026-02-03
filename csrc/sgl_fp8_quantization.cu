// Ported from sgl_kernel/csrc/gemm:
// - per_tensor_quant_fp8.cu
// - per_token_quant_fp8.cu
// - per_token_group_quant_8bit.cu (fp8 entry)
//
// JIT-only integration for FlashInfer (TVM-FFI).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include <flashinfer/vec_dtypes.cuh>

#include "tvm_ffi_utils.h"

// Match sgl_kernel's FP8 E4M3 max for CUDA.
static constexpr float FP8_E4M3_MAX = 448.0f;
static constexpr int64_t int8_code = encode_dlpack_dtype(dl_int8);

#define FULL_MASK 0xffffffff
static constexpr int kWarpSize = 32;

__device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
  // Same trick as sgl_kernel/include/utils.h
  float old;
  old = (value >= 0) ? __int_as_float(atomicMax((int*)addr, __float_as_int(value)))
                     : __uint_as_float(atomicMin((unsigned int*)addr, __float_as_uint(value)));
  return old;
}

__device__ __forceinline__ float warpReduceMax(float value) {
  value = fmaxf(value, __shfl_xor_sync(FULL_MASK, value, 16));
  value = fmaxf(value, __shfl_xor_sync(FULL_MASK, value, 8));
  value = fmaxf(value, __shfl_xor_sync(FULL_MASK, value, 4));
  value = fmaxf(value, __shfl_xor_sync(FULL_MASK, value, 2));
  value = fmaxf(value, __shfl_xor_sync(FULL_MASK, value, 1));
  return value;
}

__device__ __forceinline__ float blockReduceMax(float value) {
  static __shared__ float warpLevelMaxs[kWarpSize];
  const int laneId = threadIdx.x % kWarpSize;
  const int warpId = threadIdx.x / kWarpSize;

  value = warpReduceMax(value);

  if (laneId == 0) warpLevelMaxs[warpId] = value;
  __syncthreads();

  value = (threadIdx.x < blockDim.x / kWarpSize) ? warpLevelMaxs[laneId] : 0;
  if (warpId == 0) value = warpReduceMax(value);

  return value;
}

// ------------------------- per-tensor FP8 quant ----------------------------

template <typename T>
__global__ void per_tensor_absmax_kernel(const T* __restrict__ input, float* __restrict__ output_s,
                                        const int64_t num_elements) {
  float max_value = 0.0f;
  unsigned int tid = threadIdx.x;
  unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int grid_size = blockDim.x * gridDim.x;

  constexpr uint32_t vec_size = 16 / sizeof(T);
  using vec_t = flashinfer::vec_t<T, vec_size>;

  const int32_t num_vec_elems = static_cast<int32_t>(num_elements / vec_size);

  for (int32_t i = static_cast<int32_t>(gid); i < num_vec_elems; i += grid_size) {
    vec_t input_vec;
    input_vec.cast_load(input + i * vec_size);

#pragma unroll
    for (uint32_t j = 0; j < vec_size; ++j) {
      float val = static_cast<float>(input_vec[j]);
      max_value = fmaxf(max_value, fabsf(val));
    }
  }

  const int32_t remaining_start = num_vec_elems * vec_size;
  for (int32_t idx = remaining_start + static_cast<int32_t>(gid); idx < num_elements; idx += grid_size) {
    float val = static_cast<float>(input[idx]);
    max_value = fmaxf(max_value, fabsf(val));
  }

  max_value = blockReduceMax(max_value);

  if (tid == 0) {
    atomicMaxFloat(output_s, max_value / FP8_E4M3_MAX);
  }
}

template <typename T, typename DST_DTYPE>
__global__ void per_tensor_quant_fp8_kernel(const T* __restrict__ input, DST_DTYPE* __restrict__ output,
                                           const float* __restrict__ scale,
                                           const int64_t num_elements) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int grid_size = blockDim.x * gridDim.x;
  const float scale_val = 1.0f / (*scale);

  // Store 128 bits at a time.
  const uint32_t VEC_SIZE = 16;
  using vec_t = flashinfer::vec_t<T, VEC_SIZE>;

  const int32_t num_vec_elems = static_cast<int32_t>(num_elements / VEC_SIZE);

  for (int32_t i = gid; i < num_vec_elems; i += grid_size) {
    vec_t input_vec;
    input_vec.cast_load(input + i * VEC_SIZE);

    DST_DTYPE output_arr[VEC_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      float val = static_cast<float>(input_vec[j]) * scale_val;
      val = fmaxf(fminf(val, FP8_E4M3_MAX), -FP8_E4M3_MAX);
      output_arr[j] = static_cast<DST_DTYPE>(val);
    }
    *(uint4*)(output + i * VEC_SIZE) = *(uint4*)output_arr;
  }

  const int32_t remaining_start = num_vec_elems * VEC_SIZE;
  for (int32_t idx = remaining_start + gid; idx < num_elements; idx += grid_size) {
    float val = static_cast<float>(input[idx]) * scale_val;
    val = fmaxf(-FP8_E4M3_MAX, fminf(val, FP8_E4M3_MAX));
    output[idx] = static_cast<DST_DTYPE>(val);
  }
}

void sgl_per_tensor_quant_fp8(TensorView input, TensorView output_q, TensorView output_s, bool is_static) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_INPUT(output_s);

  CHECK_INPUT_TYPE(output_q, dl_float8_e4m3fn);
  CHECK_INPUT_TYPE(output_s, dl_float32);

  int64_t num_elements = input.numel();
  const int block_size = 256;
  const int num_blocks = std::min<int64_t>((num_elements + block_size - 1) / block_size, 1024);

  dim3 grid(num_blocks);
  dim3 block(block_size);
  auto stream = get_stream(input.device());

  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(input.dtype(), scalar_t, [&] {
    if (!is_static) {
      per_tensor_absmax_kernel<scalar_t><<<grid, block, 0, stream>>>(
          static_cast<scalar_t*>(input.data_ptr()), static_cast<float*>(output_s.data_ptr()), num_elements);
    }
    per_tensor_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3><<<grid, block, 0, stream>>>(
        static_cast<scalar_t*>(input.data_ptr()), static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()), num_elements);
    return true;
  });
}

// -------------------------- per-token FP8 quant ----------------------------

template <typename T, typename DST_DTYPE, int kTokensPerCTA = 8, int kVecSize = 16>
__global__ void per_token_quant_fp8_kernel(const T* __restrict__ input, DST_DTYPE* __restrict__ output_q,
                                          float* __restrict__ output_s, const int64_t hidden_dim,
                                          const int64_t num_tokens) {
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x & (kWarpSize - 1);
  const int token_id = blockIdx.x * kTokensPerCTA + warp_id;
  if (token_id >= num_tokens) return;

  const T* token_input = input + token_id * hidden_dim;
  DST_DTYPE* token_output = output_q + token_id * hidden_dim;
  float* token_scale = output_s + token_id;

  float max_value = 0.f;
  using vec_t = flashinfer::vec_t<T, kVecSize>;
  const int32_t num_vec_elems = static_cast<int32_t>(hidden_dim / kVecSize);

  for (int32_t i = lane_id; i < num_vec_elems; i += kWarpSize) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      max_value = fmaxf(max_value, fabsf(static_cast<float>(input_vec[j])));
    }
  }

  float warp_max = warpReduceMax(max_value);

  __shared__ float scale;
  scale = warp_max / FP8_E4M3_MAX;

  if (lane_id == 0) {
    token_scale[0] = scale;
  }
  float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

  for (int i = lane_id; i < num_vec_elems; i += kWarpSize) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);
    DST_DTYPE output_arr[kVecSize];
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      float val = static_cast<float>(input_vec[j]) * scale_inv;
      val = fmaxf(fminf(val, FP8_E4M3_MAX), -FP8_E4M3_MAX);
      output_arr[j] = static_cast<DST_DTYPE>(val);
    }
    if constexpr (kVecSize == 16) {
      *(uint4*)(token_output + i * kVecSize) = *(uint4*)output_arr;
    } else {
      for (int kk = 0; kk < kVecSize; ++kk) {
        token_output[i * kVecSize + kk] = output_arr[kk];
      }
    }
  }
}

template <typename T, typename DST_DTYPE, int kVecSize = 16>
__global__ void per_token_quant_fp8_small_batch_kernel(const T* __restrict__ input, DST_DTYPE* __restrict__ output_q,
                                                      float* __restrict__ output_s, const int64_t hidden_dim,
                                                      const int64_t num_tokens) {
  const int token_idx = blockIdx.x;
  if (token_idx >= num_tokens) return;

  const int tid = threadIdx.x;
  const int block_dim = blockDim.x;

  const T* token_input = input + token_idx * hidden_dim;
  DST_DTYPE* token_output = output_q + token_idx * hidden_dim;

  float max_value = 0.0f;
  using vec_t = flashinfer::vec_t<T, kVecSize>;
  const int32_t num_vec_elems = static_cast<int32_t>(hidden_dim / kVecSize);

  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      float val = static_cast<float>(input_vec[j]);
      max_value = fmaxf(max_value, fabsf(val));
    }
  }

  max_value = blockReduceMax(max_value);

  __shared__ float scale;
  if (tid == 0) {
    scale = max_value / FP8_E4M3_MAX;
    output_s[token_idx] = scale;
  }
  __syncthreads();

  const float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);

    DST_DTYPE output_arr[kVecSize];
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      float val = static_cast<float>(input_vec[j]) * scale_inv;
      val = fmaxf(fminf(val, FP8_E4M3_MAX), -FP8_E4M3_MAX);
      output_arr[j] = static_cast<DST_DTYPE>(val);
    }

    if constexpr (kVecSize == 16) {
      *(uint4*)(token_output + i * kVecSize) = *(uint4*)output_arr;
    } else {
      for (int kk = 0; kk < kVecSize; ++kk) {
        token_output[i * kVecSize + kk] = output_arr[kk];
      }
    }
  }
}

void sgl_per_token_quant_fp8(TensorView input, TensorView output_q, TensorView output_s) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_INPUT(output_s);

  CHECK_DIM(2, input);
  CHECK_DIM(2, output_q);
  CHECK_DIM(1, output_s);

  CHECK_INPUT_TYPE(output_q, dl_float8_e4m3fn);
  CHECK_INPUT_TYPE(output_s, dl_float32);

  int64_t num_tokens = input.size(0);
  int64_t hidden_dim = input.size(1);
  TVM_FFI_ICHECK_EQ(output_q.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(output_q.size(1), hidden_dim);
  TVM_FFI_ICHECK_EQ(output_s.size(0), num_tokens);
  TVM_FFI_ICHECK((hidden_dim % 8) == 0) << "Hidden dimension must be divisible by 8, but got " << hidden_dim;

  auto stream = get_stream(input.device());

  int device = input.device().device_id;
  int sm_count = 0;
  {
    cudaError_t status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "cudaDeviceGetAttribute(MultiProcessorCount) failed: " << cudaGetErrorString(status);
  }

  const int TOKENS_PER_CTA = 8;
  const bool use_warp_kernel = (num_tokens >= sm_count * 2LL * TOKENS_PER_CTA);
  const bool use_vec16 = ((hidden_dim % 16) == 0);

  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(input.dtype(), scalar_t, [&] {
    if (use_warp_kernel) {
      constexpr int THREADS = TOKENS_PER_CTA * kWarpSize;  // 256
      dim3 grid((num_tokens + TOKENS_PER_CTA - 1) / TOKENS_PER_CTA);
      dim3 block(THREADS);
      if (use_vec16) {
        per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 16><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()), static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()), hidden_dim, num_tokens);
      } else {
        per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 8><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()), static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()), hidden_dim, num_tokens);
      }
    } else {
      constexpr int THREADS = 256;
      dim3 grid(num_tokens);
      dim3 block(THREADS);
      if (use_vec16) {
        per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 16><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()), static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()), hidden_dim, num_tokens);
      } else {
        per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 8><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()), static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()), hidden_dim, num_tokens);
      }
    }
    return true;
  });
}

// --------------------- per-token-group FP8 quant ---------------------------

__device__ __forceinline__ float GroupReduceMax(float val) {
  unsigned mask = 0xffff;
  val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
  return val;
}

template <typename T, typename DST_DTYPE, bool IS_COLUMN_MAJOR = false, bool SCALE_UE8M0 = false,
          typename scale_packed_t = std::conditional_t<SCALE_UE8M0, uint32_t, float>>
__global__ void per_token_group_quant_8bit_kernel(
    const T* __restrict__ input, void* __restrict__ output_q, scale_packed_t* __restrict__ output_s,
    const int group_size, const int num_groups, const int groups_per_block, const float eps,
    const float min_8bit, const float max_8bit, const int num_groups_per_row = 0, const int scale_stride = 0) {
  const int threads_per_group = 16;
  const int64_t local_group_id = threadIdx.x / threads_per_group;
  const int lane_id = threadIdx.x % threads_per_group;

  const int64_t block_group_id = static_cast<int64_t>(blockIdx.x) * groups_per_block;
  const int64_t global_group_id = block_group_id + local_group_id;
  const int64_t block_group_offset = global_group_id * group_size;

  if (global_group_id >= num_groups) return;

  float local_absmax = eps;

  using scale_element_t = std::conditional_t<SCALE_UE8M0, uint8_t, float>;
  static_assert(sizeof(scale_packed_t) % sizeof(scale_element_t) == 0);

  const T* group_input = input + block_group_offset;
  DST_DTYPE* group_output = static_cast<DST_DTYPE*>(output_q) + block_group_offset;
  scale_element_t* scale_output;

  if constexpr (IS_COLUMN_MAJOR) {
    const int num_elems_per_pack = static_cast<int>(sizeof(scale_packed_t) / sizeof(scale_element_t));
    const int row_idx = static_cast<int>(global_group_id / num_groups_per_row);
    const int col_idx_unpacked = static_cast<int>(global_group_id % num_groups_per_row);
    const int col_idx = col_idx_unpacked / num_elems_per_pack;
    const int pack_idx = col_idx_unpacked % num_elems_per_pack;
    scale_output = reinterpret_cast<scale_element_t*>(output_s) +
                   (col_idx * scale_stride * num_elems_per_pack + row_idx * num_elems_per_pack + pack_idx);
  } else {
    static_assert(!SCALE_UE8M0);
    scale_output = reinterpret_cast<scale_element_t*>(output_s) + global_group_id;
  }

  constexpr uint32_t vec_size = 16 / sizeof(T);
  using vec_t = flashinfer::vec_t<T, vec_size>;
  const int32_t num_vec_elems = group_size / vec_size;

  for (int32_t i = lane_id; i < num_vec_elems; i += 16) {
    vec_t input_vec;
    input_vec.cast_load(group_input + i * vec_size);
#pragma unroll
    for (uint32_t j = 0; j < vec_size; ++j) {
      float val = static_cast<float>(input_vec[j]);
      local_absmax = fmaxf(local_absmax, fabsf(val));
    }
  }

  local_absmax = GroupReduceMax(local_absmax);

  float y_s = local_absmax / max_8bit;
  if constexpr (SCALE_UE8M0) {
    y_s = exp2f(ceilf(log2f(fmaxf(y_s, 1e-10f))));
  }

  scale_element_t y_s_quant;
  if constexpr (SCALE_UE8M0) {
    y_s_quant = static_cast<uint8_t>(static_cast<int>(log2f(y_s)) + 127);
  } else {
    y_s_quant = y_s;
  }

  if (lane_id == 0) {
    *scale_output = y_s_quant;
  }

  for (int32_t i = lane_id; i < num_vec_elems; i += 16) {
    vec_t input_vec;
    input_vec.cast_load(group_input + i * vec_size);
#pragma unroll
    for (uint32_t j = 0; j < vec_size; ++j) {
      float val = static_cast<float>(input_vec[j]);
      float q_val = fminf(fmaxf(val / y_s, min_8bit), max_8bit);
      group_output[i * vec_size + j] = DST_DTYPE(q_val);
    }
  }
}

void sgl_per_token_group_quant_fp8(TensorView input, TensorView output_q, TensorView output_s, int64_t group_size,
                                  double eps, double fp8_min, double fp8_max, bool scale_ue8m0) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_CUDA(output_s);

  CHECK_DIM(2, output_s);

  auto dst_dtype = encode_dlpack_dtype(output_q.dtype());
  TVM_FFI_ICHECK(dst_dtype == float8_e4m3fn_code || dst_dtype == int8_code)
      << "output_q must be int8 or float8_e4m3fn";

  const int64_t num_groups = input.numel() / group_size;
  TVM_FFI_ICHECK_EQ(input.numel() % group_size, 0);

  auto stream = get_stream(input.device());

  constexpr int THREADS_PER_GROUP = 16;
  int groups_per_block = 1;
  if (num_groups % 16 == 0) {
    groups_per_block = 16;
  } else if (num_groups % 8 == 0) {
    groups_per_block = 8;
  } else if (num_groups % 4 == 0) {
    groups_per_block = 4;
  } else if (num_groups % 2 == 0) {
    groups_per_block = 2;
  }

  const int num_blocks = static_cast<int>(num_groups / groups_per_block);
  const int num_threads = groups_per_block * THREADS_PER_GROUP;

  const bool is_column_major = output_s.stride(0) < output_s.stride(1);
  const int hidden_dim = static_cast<int>(input.size(input.ndim() - 1));
  const int num_groups_per_row = static_cast<int>(hidden_dim / group_size);
  const int scale_stride = static_cast<int>(output_s.stride(1));

#define LAUNCH_KERNEL(SRC_T, DST_T)                                                                         \
  do {                                                                                                      \
    dim3 grid(num_blocks);                                                                                  \
    dim3 block(num_threads);                                                                                \
    if (is_column_major) {                                                                                  \
      if (scale_ue8m0) {                                                                                    \
        TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(output_s.dtype()), int32_code)                                 \
            << "output_s must be int32 when scale_ue8m0 is True";                                           \
        per_token_group_quant_8bit_kernel<SRC_T, DST_T, true, true><<<grid, block, 0, stream>>>(            \
            static_cast<SRC_T*>(input.data_ptr()), output_q.data_ptr(), static_cast<uint32_t*>(output_s.data_ptr()), \
            static_cast<int>(group_size), static_cast<int>(num_groups), groups_per_block, (float)eps,       \
            (float)fp8_min, (float)fp8_max, num_groups_per_row, scale_stride);                              \
      } else {                                                                                              \
        TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(output_s.dtype()), float32_code)                               \
            << "output_s must be float32 when scale_ue8m0 is False";                                        \
        per_token_group_quant_8bit_kernel<SRC_T, DST_T, true, false><<<grid, block, 0, stream>>>(           \
            static_cast<SRC_T*>(input.data_ptr()), output_q.data_ptr(), static_cast<float*>(output_s.data_ptr()),    \
            static_cast<int>(group_size), static_cast<int>(num_groups), groups_per_block, (float)eps,       \
            (float)fp8_min, (float)fp8_max, num_groups_per_row, scale_stride);                              \
      }                                                                                                     \
    } else {                                                                                                \
      TVM_FFI_ICHECK(!scale_ue8m0) << "scale_ue8m0 requires output_s column-major";                          \
      TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(output_s.dtype()), float32_code)                                 \
          << "output_s must be float32 when output_s is not column-major";                                  \
      per_token_group_quant_8bit_kernel<SRC_T, DST_T, false><<<grid, block, 0, stream>>>(                   \
          static_cast<SRC_T*>(input.data_ptr()), output_q.data_ptr(), static_cast<float*>(output_s.data_ptr()),      \
          static_cast<int>(group_size), static_cast<int>(num_groups), groups_per_block, (float)eps,         \
          (float)fp8_min, (float)fp8_max);                                                                   \
    }                                                                                                       \
  } while (0)

  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(input.dtype(), scalar_t, [&] {
    if (dst_dtype == int8_code) {
      LAUNCH_KERNEL(scalar_t, int8_t);
      return true;
    } else if (dst_dtype == float8_e4m3fn_code) {
      LAUNCH_KERNEL(scalar_t, __nv_fp8_e4m3);
      return true;
    }
    TVM_FFI_ICHECK(false) << "unsupported output_q dtype";
    return false;
  });

#undef LAUNCH_KERNEL
}

void sgl_per_token_group_quant_int8(
    TensorView input,
    TensorView output_q,
    TensorView output_s,
    int64_t group_size,
    double eps,
    double int8_min,
    double int8_max) {
  // Same semantics as sgl_kernel: calls the shared 8-bit group quant kernel, output is int8.
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_CUDA(output_s);

  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(output_q.dtype()), int8_code) << "output_q must be int8";
  // Delegate to the fp8 entry with scale_ue8m0=false (int8 path doesn't use ue8m0 scale packing).
  sgl_per_token_group_quant_fp8(
      input,
      output_q,
      output_s,
      group_size,
      eps,
      int8_min,
      int8_max,
      /*scale_ue8m0=*/false);
}

