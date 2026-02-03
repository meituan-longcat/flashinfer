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
// Ported from sgl_kernel/csrc/attention/merge_attn_states.cu.
// Implements merge_state_v2 (merge attention states) for CUDA.

#include <algorithm>
#include <cstdint>
#include <limits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tvm_ffi_utils.h"

using tvm::ffi::Tensor;

// Helper conversions (float/half/bfloat16)
inline __device__ float to_float(float u) { return u; }
inline __device__ float to_float(half u) { return __half2float(u); }
inline __device__ float to_float(__nv_bfloat16 u) { return __bfloat162float(u); }

inline __device__ void from_float(float& d, float s) { d = s; }
inline __device__ void from_float(half& d, float s) { d = __float2half(s); }
inline __device__ void from_float(__nv_bfloat16& d, float s) { d = __float2bfloat16(s); }

// Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005 (same as sgl_kernel).
template <typename scalar_t, uint32_t NUM_THREADS>
__global__ void merge_attn_states_kernel(scalar_t* __restrict__ output, float* __restrict__ output_lse,
                                        const scalar_t* __restrict__ prefix_output,
                                        const float* __restrict__ prefix_lse,
                                        const scalar_t* __restrict__ suffix_output,
                                        const float* __restrict__ suffix_lse, uint32_t num_tokens, uint32_t num_heads,
                                        uint32_t head_size) {
  using pack_128b_t = uint4;
  const uint32_t pack_size = 16 / sizeof(scalar_t);
  const uint32_t threads_per_head = head_size / pack_size;

  const uint32_t global_idx = blockIdx.x * NUM_THREADS + threadIdx.x;
  const uint32_t token_head_threads = num_tokens * num_heads * threads_per_head;
  if (global_idx >= token_head_threads) return;

  // global_idx -> token_idx + head_idx + pack_idx
  const uint32_t token_head_idx = global_idx / threads_per_head;
  const uint32_t pack_idx = global_idx % threads_per_head;
  const uint32_t token_idx = token_head_idx / num_heads;
  const uint32_t head_idx = token_head_idx % num_heads;

  const uint32_t pack_offset = pack_idx * pack_size;
  const uint32_t head_offset = token_idx * num_heads * head_size + head_idx * head_size;

  const scalar_t* prefix_head_ptr = prefix_output + head_offset;
  const scalar_t* suffix_head_ptr = suffix_output + head_offset;
  scalar_t* output_head_ptr = output + head_offset;

  float p_lse = prefix_lse[token_idx * num_heads + head_idx];
  float s_lse = suffix_lse[token_idx * num_heads + head_idx];
  p_lse = isinf(p_lse) ? -std::numeric_limits<float>::infinity() : p_lse;
  s_lse = isinf(s_lse) ? -std::numeric_limits<float>::infinity() : s_lse;

  const float max_lse = fmaxf(p_lse, s_lse);
  p_lse = p_lse - max_lse;
  s_lse = s_lse - max_lse;
  const float p_se = expf(p_lse);
  const float s_se = expf(s_lse);
  const float out_se = p_se + s_se;
  const float p_scale = p_se / out_se;
  const float s_scale = s_se / out_se;

  if (pack_offset < head_size) {
    // Pack 128b load
    pack_128b_t p_out_pack = reinterpret_cast<const pack_128b_t*>(prefix_head_ptr)[pack_offset / pack_size];
    pack_128b_t s_out_pack = reinterpret_cast<const pack_128b_t*>(suffix_head_ptr)[pack_offset / pack_size];
    pack_128b_t o_out_pack;

#pragma unroll
    for (uint32_t i = 0; i < pack_size; ++i) {
      const float p_out_f = to_float(reinterpret_cast<const scalar_t*>(&p_out_pack)[i]);
      const float s_out_f = to_float(reinterpret_cast<const scalar_t*>(&s_out_pack)[i]);
      const float o_out_f = p_out_f * p_scale + (s_out_f * s_scale);
      from_float(reinterpret_cast<scalar_t*>(&o_out_pack)[i], o_out_f);
    }

    reinterpret_cast<pack_128b_t*>(output_head_ptr)[pack_offset / pack_size] = o_out_pack;
  }

  // Write lse once per (token, head)
  if (output_lse != nullptr && pack_idx == 0) {
    float out_lse = logf(out_se) + max_lse;
    output_lse[token_idx * num_heads + head_idx] = out_lse;
  }
}

template <typename scalar_t>
static void merge_attn_states_launcher(TensorView v_a, TensorView s_a, TensorView v_b, TensorView s_b,
                                       TensorView v_merged, TensorView s_merged, cudaStream_t stream) {
  constexpr uint32_t NUM_THREADS = 128;
  const uint32_t num_tokens = static_cast<uint32_t>(v_merged.size(0));
  const uint32_t num_heads = static_cast<uint32_t>(v_merged.size(1));
  const uint32_t head_size = static_cast<uint32_t>(v_merged.size(2));

  const uint32_t pack_size = 16 / sizeof(scalar_t);
  TVM_FFI_ICHECK(head_size % pack_size == 0) << "head_size must be multiple of pack_size=" << pack_size;
  const uint32_t threads_per_head = head_size / pack_size;
  const uint32_t total_threads = num_tokens * num_heads * threads_per_head;

  dim3 block(NUM_THREADS);
  dim3 grid((total_threads + NUM_THREADS - 1) / NUM_THREADS);

  merge_attn_states_kernel<scalar_t, NUM_THREADS><<<grid, block, 0, stream>>>(
      static_cast<scalar_t*>(v_merged.data_ptr()),
      static_cast<float*>(s_merged.data_ptr()),
      static_cast<const scalar_t*>(v_a.data_ptr()),
      static_cast<const float*>(s_a.data_ptr()),
      static_cast<const scalar_t*>(v_b.data_ptr()),
      static_cast<const float*>(s_b.data_ptr()),
      num_tokens,
      num_heads,
      head_size);
}

void merge_state_v2(TensorView v_a, TensorView s_a, TensorView v_b, TensorView s_b, TensorView v_merged,
                    TensorView s_merged) {
  CHECK_INPUT(v_a);
  CHECK_INPUT(s_a);
  CHECK_INPUT(v_b);
  CHECK_INPUT(s_b);
  CHECK_INPUT(v_merged);
  CHECK_INPUT(s_merged);

  CHECK_DIM(3, v_a);
  CHECK_DIM(2, s_a);
  CHECK_DIM(3, v_b);
  CHECK_DIM(2, s_b);
  CHECK_DIM(3, v_merged);
  CHECK_DIM(2, s_merged);

  CHECK_DEVICE(s_a, v_a);
  CHECK_DEVICE(v_b, v_a);
  CHECK_DEVICE(s_b, v_a);
  CHECK_DEVICE(v_merged, v_a);
  CHECK_DEVICE(s_merged, v_a);

  TVM_FFI_ICHECK_EQ(v_a.size(0), s_a.size(0));
  TVM_FFI_ICHECK_EQ(v_b.size(0), s_b.size(0));
  TVM_FFI_ICHECK_EQ(v_a.size(0), v_b.size(0));
  TVM_FFI_ICHECK_EQ(v_a.size(1), v_b.size(1));
  TVM_FFI_ICHECK_EQ(v_a.size(2), v_b.size(2));
  TVM_FFI_ICHECK_EQ(s_a.size(1), s_b.size(1));
  TVM_FFI_ICHECK_EQ(v_a.size(1), s_a.size(1));

  // lse must be fp32
  TVM_FFI_ICHECK_EQ(s_a.dtype(), dl_float32) << "s_a must be float32";
  TVM_FFI_ICHECK_EQ(s_b.dtype(), dl_float32) << "s_b must be float32";
  TVM_FFI_ICHECK_EQ(s_merged.dtype(), dl_float32) << "s_merged must be float32";

  // v dtypes must match
  TVM_FFI_ICHECK_EQ(v_a.dtype(), v_b.dtype());
  TVM_FFI_ICHECK_EQ(v_a.dtype(), v_merged.dtype());

  cudaSetDevice(v_a.device().device_id);
  const cudaStream_t stream = get_stream(v_a.device());

  switch (encode_dlpack_dtype(v_merged.dtype())) {
    case float16_code: {
      merge_attn_states_launcher<half>(v_a, s_a, v_b, s_b, v_merged, s_merged, stream);
      break;
    }
    case bfloat16_code: {
      merge_attn_states_launcher<__nv_bfloat16>(v_a, s_a, v_b, s_b, v_merged, s_merged, stream);
      break;
    }
    case float32_code: {
      merge_attn_states_launcher<float>(v_a, s_a, v_b, s_b, v_merged, s_merged, stream);
      break;
    }
    default: {
      TVM_FFI_ICHECK(false) << "Unsupported v dtype for merge_state_v2: " << v_merged.dtype();
    }
  }

  cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess) << "merge_state_v2 kernel failed: " << cudaGetErrorString(status);
}

