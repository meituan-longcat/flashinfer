// Ported from sgl_kernel/csrc/moe/moe_fused_gate.cu
// JIT-only integration for FlashInfer (TVM-FFI).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <type_traits>

#include <cutlass/array.h>

#include "tvm_ffi_utils.h"

template <typename T>
__host__ __device__ __forceinline__ T MAX(T a, T b) {
  return a > b ? a : b;
}

template <typename T, int N>
using AlignedArray = cutlass::AlignedArray<T, N>;

// Convert to float for comparisons and math.
template <typename T>
__device__ inline float to_float(const T& x) {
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

template <typename T>
__device__ inline bool cmp_gt(const T& a, const T& b) {
  if constexpr (std::is_same_v<T, float>) {
    return a > b;
  } else {
    return to_float(a) > to_float(b);
  }
}

template <typename T>
__device__ inline bool cmp_eq(const T& a, const T& b) {
  if constexpr (std::is_same_v<T, float>) {
    return a == b;
  } else {
    return to_float(a) == to_float(b);
  }
}

static constexpr int WARP_SIZE = 32;
static constexpr int WARPS_PER_CTA = 6;
static constexpr int MAX_VPT = 32;

template <typename T, int N>
using Array = AlignedArray<T, N>;
template <typename T>
using AccessType = AlignedArray<T, MAX_VPT>;

template <typename T, typename Params>
__device__ void moe_fused_gate_impl(
    void* input,
    void* bias,
    float* output_ptr,
    int32_t* indices_ptr,
    int64_t num_rows,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    Params params) {
  int tidx = threadIdx.x;
  int64_t thread_row =
      blockIdx.x * params.ROWS_PER_CTA + threadIdx.y * params.ROWS_PER_WARP + tidx / params.THREADS_PER_ROW;
  if (thread_row >= num_rows) {
    return;
  }

  int64_t topk_excluding_share_expert_fusion = topk - num_fused_shared_experts;

  auto* input_ptr = reinterpret_cast<T*>(input);
  auto* bias_ptr = reinterpret_cast<T*>(bias);
  auto* thread_row_ptr = input_ptr + thread_row * params.NUM_EXPERTS;

  int thread_group_idx = tidx % params.THREADS_PER_ROW;
  int first_elt_read_by_thread = thread_group_idx * params.VPT;

  T* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;
  Array<T, MAX_VPT> row_chunk;
  AccessType<T> const* vec_thread_read_ptr = reinterpret_cast<AccessType<T> const*>(thread_read_ptr);

  T* bias_thread_read_ptr = bias_ptr + first_elt_read_by_thread;
  Array<T, MAX_VPT> bias_chunk;
  AccessType<T> const* vec_bias_thread_read_ptr = reinterpret_cast<AccessType<T> const*>(bias_thread_read_ptr);

#pragma unroll
  for (int ii = 0; ii < params.VPT; ++ii) {
    row_chunk[ii] = vec_thread_read_ptr[0][ii];
    bias_chunk[ii] = vec_bias_thread_read_ptr[0][ii];
  }

  __syncthreads();

  // Sigmoid
#pragma unroll
  for (int ii = 0; ii < params.VPT; ++ii) {
    float v = to_float(row_chunk[ii]);
    float s = 1.0f / (1.0f + expf(-v));
    if constexpr (std::is_same_v<T, float>) {
      row_chunk[ii] = s;
    } else if constexpr (std::is_same_v<T, __half>) {
      row_chunk[ii] = __float2half_rn(s);
    } else {
      row_chunk[ii] = __float2bfloat16(s);
    }
  }
  __syncthreads();

  // Add bias
#pragma unroll
  for (int ii = 0; ii < params.VPT; ++ii) {
    // bias_chunk = sigmoid(input) + bias
    float v = to_float(row_chunk[ii]) + to_float(bias_chunk[ii]);
    if constexpr (std::is_same_v<T, float>) {
      bias_chunk[ii] = v;
    } else if constexpr (std::is_same_v<T, __half>) {
      bias_chunk[ii] = __float2half_rn(v);
    } else {
      bias_chunk[ii] = __float2bfloat16(v);
    }
  }

  // Exclude Groups: keep topk_group groups, exclude the rest (by setting to +inf).
#pragma unroll
  for (int k_idx = 0; k_idx < params.THREADS_PER_ROW - topk_group; ++k_idx) {
    int expert = first_elt_read_by_thread;
    T max_val = static_cast<T>(-FLT_MAX);
    T max_val_second = static_cast<T>(-FLT_MAX);
#pragma unroll
    for (int ii = 0; ii < params.VPT; ++ii) {
      T val = bias_chunk[ii];
      if (cmp_gt(val, max_val)) {
        max_val_second = max_val;
        max_val = val;
      } else if (cmp_gt(val, max_val_second)) {
        max_val_second = val;
      }
    }

    // pick top2 in group and sum
    T max_sum = max_val + max_val_second;

    // argmin reduce (higher indices win) to find group to exclude
#pragma unroll
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
      T other_max_sum = static_cast<T>(__shfl_xor_sync(0xFFFFFFFF, to_float(max_sum), mask, params.THREADS_PER_ROW));
      int other_expert = __shfl_xor_sync(0xFFFFFFFF, expert, mask, params.THREADS_PER_ROW);

      if (cmp_gt(max_sum, other_max_sum) || (cmp_eq(other_max_sum, max_sum) && other_expert > expert)) {
        max_sum = other_max_sum;
        expert = other_expert;
      }
    }

    if (k_idx < params.THREADS_PER_ROW - topk_group) {
      int const thread_to_clear_in_group = expert / params.VPT;
      if (thread_group_idx == thread_to_clear_in_group) {
#pragma unroll
        for (int ii = 0; ii < params.VPT; ++ii) {
          // +inf sentinel for exclusion
          if constexpr (std::is_same_v<T, float>) {
            bias_chunk[ii] = FLT_MAX;
          } else if constexpr (std::is_same_v<T, __half>) {
            bias_chunk[ii] = __float2half_rn(FLT_MAX);
          } else {
            bias_chunk[ii] = __float2bfloat16(FLT_MAX);
          }
        }
      }
    }
  }

  __syncthreads();

  // Topk (excluding fused shared experts)
  float output_sum = 0.0f;
  for (int k_idx = 0; k_idx < topk_excluding_share_expert_fusion; ++k_idx) {
    T max_val = bias_chunk[0];
    int expert = first_elt_read_by_thread;

    // if excluded, treat as -inf
    if (!cmp_eq(max_val, static_cast<T>(FLT_MAX))) {
#pragma unroll
      for (int ii = 1; ii < params.VPT; ++ii) {
        T val = bias_chunk[ii];
        if (cmp_gt(val, max_val)) {
          max_val = val;
          expert = first_elt_read_by_thread + ii;
        }
      }
    } else {
      max_val = static_cast<T>(-FLT_MAX);
    }

    // argmax reduce (lower indices win)
#pragma unroll
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
      T other_max = static_cast<T>(__shfl_xor_sync(0xFFFFFFFF, to_float(max_val), mask, params.THREADS_PER_ROW));
      int other_expert = __shfl_xor_sync(0xFFFFFFFF, expert, mask, params.THREADS_PER_ROW);
      if (cmp_gt(other_max, max_val) || (cmp_eq(other_max, max_val) && other_expert < expert)) {
        max_val = other_max;
        expert = other_expert;
      }
    }

    int thread_to_clear_in_group = expert / params.VPT;
    int64_t idx = topk * thread_row + k_idx;

    if (thread_group_idx == thread_to_clear_in_group) {
      int expert_to_clear_in_thread = expert % params.VPT;
      bias_chunk[expert_to_clear_in_thread] = static_cast<T>(-FLT_MAX);
      output_ptr[idx] = to_float(row_chunk[expert_to_clear_in_thread]);
      indices_ptr[idx] = static_cast<int32_t>(expert);
    }

    if (thread_group_idx == 0) {
      output_sum += output_ptr[idx];
    }
    __syncthreads();
  }

  // Fused shared experts
  if (thread_group_idx == 0 && num_fused_shared_experts > 0) {
    int64_t last_idx = topk * thread_row + topk_excluding_share_expert_fusion;
    int64_t expert_offset = 0;
    indices_ptr[last_idx] = static_cast<int32_t>(params.NUM_EXPERTS + expert_offset);
    output_ptr[last_idx] = output_sum / static_cast<float>(routed_scaling_factor);

    if (num_fused_shared_experts > 1) {
      for (int i = 1; i < num_fused_shared_experts; ++i) {
        ++last_idx;
        ++expert_offset;
        indices_ptr[last_idx] = static_cast<int32_t>(params.NUM_EXPERTS + expert_offset);
        output_ptr[last_idx] = output_sum / static_cast<float>(routed_scaling_factor);
      }
    }
  }
  __syncthreads();

  // Rescale output: normalize to sum=1, optionally scale routed experts on output.
  if (thread_group_idx == 0) {
    float inv = 1.0f / output_sum;
#pragma unroll
    for (int ii = 0; ii < topk; ++ii) {
      int64_t const idx = topk * thread_row + ii;
      output_ptr[idx] = output_ptr[idx] * inv;
      if (apply_routed_scaling_factor_on_output) {
        output_ptr[idx] *= static_cast<float>(routed_scaling_factor);
      }
    }
  }
}

// Dynamic kernel (runtime configuration).
template <typename T>
__global__ void moe_fused_gate_kernel_dynamic(
    void* input,
    void* bias,
    float* output_ptr,
    int32_t* indices_ptr,
    int64_t num_rows,
    int32_t num_experts,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
  struct Params {
    int32_t NUM_EXPERTS;
    int32_t VPT;
    int32_t THREADS_PER_ROW;
    int32_t ROWS_PER_WARP;
    int32_t ROWS_PER_CTA;
    int32_t WARPS_PER_CTA;
  } params;

  params.NUM_EXPERTS = num_experts;
  params.VPT = static_cast<int32_t>(num_experts / num_expert_group);
  params.THREADS_PER_ROW = static_cast<int32_t>(num_expert_group);
  params.ROWS_PER_WARP = MAX(1, WARP_SIZE / params.THREADS_PER_ROW);
  params.WARPS_PER_CTA = WARPS_PER_CTA;
  params.ROWS_PER_CTA = params.WARPS_PER_CTA * params.ROWS_PER_WARP;

  moe_fused_gate_impl<T>(
      input,
      bias,
      output_ptr,
      indices_ptr,
      num_rows,
      topk_group,
      topk,
      num_fused_shared_experts,
      routed_scaling_factor,
      apply_routed_scaling_factor_on_output,
      params);
}

void moe_fused_gate(
    TensorView input,
    TensorView bias,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    TensorView output,
    TensorView indices) {
  CHECK_CUDA(input);
  CHECK_CUDA(bias);
  CHECK_CUDA(output);
  CHECK_CUDA(indices);
  CHECK_DEVICE(input, bias);
  CHECK_DEVICE(input, output);
  CHECK_DEVICE(input, indices);

  CHECK_DIM(2, input);
  TVM_FFI_ICHECK(bias.dim() == 1 || bias.dim() == 2) << "bias must be 1D (num_experts) or 2D (1, num_experts)";
  CHECK_DIM(2, output);
  CHECK_DIM(2, indices);

  TVM_FFI_ICHECK(input.dtype() == dl_float32 || input.dtype() == dl_float16 || input.dtype() == dl_bfloat16)
      << "input must be float32/float16/bfloat16";
  TVM_FFI_ICHECK(bias.dtype() == input.dtype()) << "bias dtype must match input dtype";
  CHECK_INPUT_TYPE(output, dl_float32);
  CHECK_INPUT_TYPE(indices, dl_int32);

  int64_t num_rows = input.size(0);
  int32_t num_experts = static_cast<int32_t>(input.size(1));
  TVM_FFI_ICHECK_EQ(output.size(0), num_rows);
  TVM_FFI_ICHECK_EQ(indices.size(0), num_rows);
  TVM_FFI_ICHECK_EQ(output.size(1), topk);
  TVM_FFI_ICHECK_EQ(indices.size(1), topk);

  int64_t bias_n = (bias.dim() == 1) ? bias.size(0) : bias.size(1);
  TVM_FFI_ICHECK_EQ(bias_n, num_experts) << "bias last dim must equal num_experts";

  // Checks from sgl_kernel
  TVM_FFI_ICHECK((num_experts & (num_experts - 1)) == 0) << "num_experts must be power of 2, got " << num_experts;
  TVM_FFI_ICHECK(num_experts % num_expert_group == 0)
      << "num_experts must be divisible by num_expert_group, got " << num_experts << " / " << num_expert_group;
  int computed_vpt = num_experts / static_cast<int>(num_expert_group);
  TVM_FFI_ICHECK(computed_vpt <= MAX_VPT)
      << "num_experts/num_expert_group (" << computed_vpt << ") exceeds MAX_VPT (" << MAX_VPT << ")";

  int64_t rows_per_warp = MAX<int64_t>(1, WARP_SIZE / num_expert_group);
  int64_t num_warps = (num_rows + rows_per_warp - 1) / rows_per_warp;
  int64_t num_blocks = (num_warps + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  dim3 block_dim(WARP_SIZE, WARPS_PER_CTA);

  auto device = input.device();
  auto stream = get_stream(device);

  void* bias_ptr = bias.data_ptr();
  if (bias.dim() == 2) {
    // treat [1, num_experts] as flattened
    TVM_FFI_ICHECK_EQ(bias.size(0), 1);
  }

  if (input.dtype() == dl_bfloat16) {
    moe_fused_gate_kernel_dynamic<__nv_bfloat16><<<num_blocks, block_dim, 0, stream>>>(
        input.data_ptr(),
        bias_ptr,
        static_cast<float*>(output.data_ptr()),
        static_cast<int32_t*>(indices.data_ptr()),
        num_rows,
        num_experts,
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output);
  } else if (input.dtype() == dl_float16) {
    moe_fused_gate_kernel_dynamic<__half><<<num_blocks, block_dim, 0, stream>>>(
        input.data_ptr(),
        bias_ptr,
        static_cast<float*>(output.data_ptr()),
        static_cast<int32_t*>(indices.data_ptr()),
        num_rows,
        num_experts,
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output);
  } else {
    moe_fused_gate_kernel_dynamic<float><<<num_blocks, block_dim, 0, stream>>>(
        input.data_ptr(),
        bias_ptr,
        static_cast<float*>(output.data_ptr()),
        static_cast<int32_t*>(indices.data_ptr()),
        num_rows,
        num_experts,
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output);
  }
}

