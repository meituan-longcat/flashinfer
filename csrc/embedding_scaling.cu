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
// Ported from sgl_kernel/csrc/embedding_scaling/embedding_scaling.cu/.cuh.
// This file provides:
// - compute_n_gram_ids_v2
// - update_token_table

#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>

#include "tvm_ffi_utils.h"

using tvm::ffi::Tensor;

namespace flashinfer_embedding_scaling {

__global__ void ComputeNGramIdsV2Kernel(int batch_size, int oe_n, int oe_k, const int* __restrict__ oe_weights,
                                       const int* __restrict__ oe_mods,
                                       const int* __restrict__ exclusive_oe_embeder_size_sums,
                                       const int* __restrict__ tokens,
                                       const int* __restrict__ exclusive_req_len_sums,
                                       const int* __restrict__ oe_token_table, int max_context_len,
                                       const int64_t* __restrict__ row_indices,
                                       const int* __restrict__ column_starts, int* __restrict__ n_gram_ids) {
  const int req_id = static_cast<int>(blockIdx.x) % batch_size;
  const int config_id = (static_cast<int>(blockIdx.x) - req_id) / batch_size;
  const int k = config_id % oe_k;
  const int n = (config_id - (config_id % oe_k)) / oe_k;  // n is (real_n - 2)

  const int oe_weight_base_idx = n * oe_k * oe_n + k * oe_n;
  const int oe_mod = oe_mods[n * oe_k + k];

  // stride loop over tokens of this req
  for (int i = exclusive_req_len_sums[req_id] + static_cast<int>(threadIdx.x);
       i < exclusive_req_len_sums[req_id + 1]; i += static_cast<int>(blockDim.x)) {
    uint64_t n_gram_id = 0;
    // current token offset within request
    int current_token_offset = i - exclusive_req_len_sums[req_id];
    // request start in token table
    int req_token_table_index = static_cast<int>(row_indices[req_id]) * max_context_len;
    // current token position in token table
    int current_token_table_index =
        req_token_table_index + column_starts[req_id] + current_token_offset;

    for (int j = 0; j < n + 2; j++) {
      if (current_token_table_index - j < req_token_table_index) {
        break;
      }
      const int table_token = oe_token_table[current_token_table_index - j];
      if (table_token < 0) {
        break;
      }
      const uint64_t term =
          static_cast<uint64_t>(table_token) * static_cast<uint64_t>(oe_weights[oe_weight_base_idx + j]);
      n_gram_id += term % static_cast<uint64_t>(oe_mod);
    }
    n_gram_id %= static_cast<uint64_t>(oe_mod);
    n_gram_id += static_cast<uint64_t>(exclusive_oe_embeder_size_sums[n * oe_k + k]);

    // [token_num, oe_n-1, oe_k] flattened as [token_num, (oe_n-1)*oe_k]
    n_gram_ids[i * (oe_n - 1) * oe_k + n * oe_k + k] = static_cast<int>(n_gram_id);
  }
}

__global__ void UpdateTokenTableKernel(int batch_size, const int* __restrict__ tokens,
                                      int* __restrict__ oe_token_table, int max_context_len,
                                      const int64_t* __restrict__ row_indices,
                                      const int* __restrict__ column_starts,
                                      const int* __restrict__ req_lens, int ignore_token_num,
                                      const int* __restrict__ ignore_tokens) {
  const int req_id = static_cast<int>(blockIdx.x) % batch_size;
  int start = 0;
  for (int i = 0; i < req_id; i++) {
    start += req_lens[i];
  }
  const int end = start + req_lens[req_id];

  for (int i = start + static_cast<int>(threadIdx.x); i < end; i += static_cast<int>(blockDim.x)) {
    int current_token_offset = i - start;
    int req_token_table_index = static_cast<int>(row_indices[req_id]) * max_context_len;
    int current_token_table_index =
        req_token_table_index + column_starts[req_id] + current_token_offset;
    int t = tokens[i];
    oe_token_table[current_token_table_index] = t;
    for (int j = 0; j < ignore_token_num; j++) {
      if (ignore_tokens[j] == t) {
        oe_token_table[current_token_table_index] = -t;
        break;
      }
    }
  }
}

}  // namespace flashinfer_embedding_scaling

cudaError_t ComputeNGramIdsV2(int batch_size, int oe_n, int oe_k, const int* oe_weights,
                             const int* oe_mods, const int* exclusive_oe_embeder_size_sums,
                             const int* tokens, const int* exclusive_req_len_sums,
                             const int* oe_token_table, int max_context_len,
                             const int64_t* row_indices, const int* column_starts, int* n_gram_ids,
                             cudaStream_t stream) {
  constexpr int kBlockThreads = 256;
  const int num_configs = (oe_n - 1) * oe_k;
  const int grid_size = num_configs * batch_size;
  flashinfer_embedding_scaling::ComputeNGramIdsV2Kernel<<<dim3(grid_size), dim3(kBlockThreads), 0, stream>>>(
      batch_size, oe_n, oe_k, oe_weights, oe_mods, exclusive_oe_embeder_size_sums, tokens,
      exclusive_req_len_sums, oe_token_table, max_context_len, row_indices, column_starts, n_gram_ids);
  return cudaGetLastError();
}

cudaError_t UpdateTokenTable(int batch_size, const int* tokens, int* oe_token_table, int max_context_len,
                            const int64_t* row_indices, const int* column_starts, const int* req_lens,
                            int ignore_token_num, const int* ignore_tokens, cudaStream_t stream) {
  if (batch_size <= 0) return cudaSuccess;
  constexpr int kBlockThreads = 256;
  flashinfer_embedding_scaling::UpdateTokenTableKernel<<<dim3(batch_size), dim3(kBlockThreads), 0, stream>>>(
      batch_size, tokens, oe_token_table, max_context_len, row_indices, column_starts, req_lens,
      ignore_token_num, ignore_tokens);
  return cudaGetLastError();
}

void compute_n_gram_ids_v2(int64_t oe_n, int64_t oe_k, TensorView oe_weights, TensorView oe_mods,
                          TensorView exclusive_oe_embeder_size_sums, TensorView tokens,
                          TensorView exclusive_req_len_sums, TensorView oe_token_table,
                          TensorView row_indices, TensorView column_starts, TensorView n_gram_ids) {
  CHECK_INPUT(oe_weights);
  CHECK_INPUT(oe_mods);
  CHECK_INPUT(exclusive_oe_embeder_size_sums);
  CHECK_INPUT(tokens);
  CHECK_INPUT(exclusive_req_len_sums);
  CHECK_INPUT(oe_token_table);
  CHECK_INPUT(row_indices);
  CHECK_INPUT(column_starts);
  CHECK_INPUT(n_gram_ids);

  auto device = tokens.device();
  CHECK_DEVICE(oe_weights, tokens);
  CHECK_DEVICE(oe_mods, tokens);
  CHECK_DEVICE(exclusive_oe_embeder_size_sums, tokens);
  CHECK_DEVICE(exclusive_req_len_sums, tokens);
  CHECK_DEVICE(oe_token_table, tokens);
  CHECK_DEVICE(row_indices, tokens);
  CHECK_DEVICE(column_starts, tokens);
  CHECK_DEVICE(n_gram_ids, tokens);

  CHECK_DIM(3, oe_weights);
  CHECK_DIM(2, oe_mods);
  CHECK_DIM(1, exclusive_oe_embeder_size_sums);
  CHECK_DIM(1, tokens);
  CHECK_DIM(1, exclusive_req_len_sums);
  CHECK_DIM(2, oe_token_table);
  CHECK_DIM(1, row_indices);
  CHECK_DIM(1, column_starts);
  CHECK_DIM(2, n_gram_ids);

  const int batch_size = static_cast<int>(exclusive_req_len_sums.size(0) - 1);
  const int max_context_len = static_cast<int>(oe_token_table.size(1));

  TVM_FFI_ICHECK_EQ(oe_weights.dtype(), dl_int32) << "oe_weights must be int32";
  TVM_FFI_ICHECK_EQ(oe_mods.dtype(), dl_int32) << "oe_mods must be int32";
  TVM_FFI_ICHECK_EQ(exclusive_oe_embeder_size_sums.dtype(), dl_int32)
      << "exclusive_oe_embeder_size_sums must be int32";
  TVM_FFI_ICHECK_EQ(tokens.dtype(), dl_int32) << "tokens must be int32";
  TVM_FFI_ICHECK_EQ(exclusive_req_len_sums.dtype(), dl_int32) << "exclusive_req_len_sums must be int32";
  TVM_FFI_ICHECK_EQ(oe_token_table.dtype(), dl_int32) << "oe_token_table must be int32";
  TVM_FFI_ICHECK_EQ(row_indices.dtype(), dl_int64) << "row_indices must be int64";
  TVM_FFI_ICHECK_EQ(column_starts.dtype(), dl_int32) << "column_starts must be int32";
  TVM_FFI_ICHECK_EQ(n_gram_ids.dtype(), dl_int32) << "n_gram_ids must be int32";

  TVM_FFI_ICHECK_EQ(oe_weights.size(0), oe_n - 1);
  TVM_FFI_ICHECK_EQ(oe_weights.size(1), oe_k);
  TVM_FFI_ICHECK_EQ(oe_weights.size(2), oe_n);
  TVM_FFI_ICHECK_EQ(oe_mods.size(0), oe_n - 1);
  TVM_FFI_ICHECK_EQ(oe_mods.size(1), oe_k);
  TVM_FFI_ICHECK_EQ(row_indices.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(column_starts.size(0), batch_size);
  TVM_FFI_ICHECK(exclusive_oe_embeder_size_sums.size(0) >= (oe_n - 1) * oe_k)
      << "exclusive_oe_embeder_size_sums.size(0) must be >= (oe_n - 1) * oe_k";
  TVM_FFI_ICHECK_EQ(n_gram_ids.size(1), (oe_n - 1) * oe_k);

  cudaSetDevice(device.device_id);
  const cudaStream_t stream = get_stream(device);
  cudaError_t status =
      ComputeNGramIdsV2(batch_size, static_cast<int>(oe_n), static_cast<int>(oe_k),
                        static_cast<const int*>(oe_weights.data_ptr()),
                        static_cast<const int*>(oe_mods.data_ptr()),
                        static_cast<const int*>(exclusive_oe_embeder_size_sums.data_ptr()),
                        static_cast<const int*>(tokens.data_ptr()),
                        static_cast<const int*>(exclusive_req_len_sums.data_ptr()),
                        static_cast<const int*>(oe_token_table.data_ptr()), max_context_len,
                        static_cast<const int64_t*>(row_indices.data_ptr()),
                        static_cast<const int*>(column_starts.data_ptr()),
                        static_cast<int*>(n_gram_ids.data_ptr()), stream);
  TVM_FFI_ICHECK(status == cudaSuccess) << "ComputeNGramIdsV2 failed: " << cudaGetErrorString(status);
}

void update_token_table(TensorView tokens, TensorView oe_token_table, TensorView row_indices,
                        TensorView column_starts, TensorView req_lens, TensorView ignore_tokens) {
  CHECK_INPUT(tokens);
  CHECK_INPUT(oe_token_table);
  CHECK_INPUT(row_indices);
  CHECK_INPUT(column_starts);
  CHECK_INPUT(req_lens);
  // ignore_tokens can be empty (numel==0) but should be CUDA tensor; we still CHECK_INPUT for simplicity.
  CHECK_INPUT(ignore_tokens);

  CHECK_DIM(1, tokens);
  CHECK_DIM(2, oe_token_table);
  CHECK_DIM(1, row_indices);
  CHECK_DIM(1, column_starts);
  CHECK_DIM(1, req_lens);
  CHECK_DIM(1, ignore_tokens);

  auto device = tokens.device();
  CHECK_DEVICE(oe_token_table, tokens);
  CHECK_DEVICE(row_indices, tokens);
  CHECK_DEVICE(column_starts, tokens);
  CHECK_DEVICE(req_lens, tokens);
  CHECK_DEVICE(ignore_tokens, tokens);

  TVM_FFI_ICHECK_EQ(tokens.dtype(), dl_int32) << "tokens must be int32";
  TVM_FFI_ICHECK_EQ(oe_token_table.dtype(), dl_int32) << "oe_token_table must be int32";
  TVM_FFI_ICHECK_EQ(row_indices.dtype(), dl_int64) << "row_indices must be int64";
  TVM_FFI_ICHECK_EQ(column_starts.dtype(), dl_int32) << "column_starts must be int32";
  TVM_FFI_ICHECK_EQ(req_lens.dtype(), dl_int32) << "req_lens must be int32";
  TVM_FFI_ICHECK_EQ(ignore_tokens.dtype(), dl_int32) << "ignore_tokens must be int32";

  const int batch_size = static_cast<int>(req_lens.size(0));
  const int max_context_len = static_cast<int>(oe_token_table.size(1));
  TVM_FFI_ICHECK_EQ(row_indices.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(column_starts.size(0), batch_size);

  const int ignore_token_num = static_cast<int>(ignore_tokens.size(0));
  const int* ignore_ptr = ignore_token_num > 0 ? static_cast<const int*>(ignore_tokens.data_ptr()) : nullptr;

  cudaSetDevice(device.device_id);
  const cudaStream_t stream = get_stream(device);
  cudaError_t status =
      UpdateTokenTable(batch_size, static_cast<const int*>(tokens.data_ptr()),
                       static_cast<int*>(oe_token_table.data_ptr()), max_context_len,
                       static_cast<const int64_t*>(row_indices.data_ptr()),
                       static_cast<const int*>(column_starts.data_ptr()),
                       static_cast<const int*>(req_lens.data_ptr()), ignore_token_num, ignore_ptr, stream);
  TVM_FFI_ICHECK(status == cudaSuccess) << "UpdateTokenTable failed: " << cudaGetErrorString(status);
}

