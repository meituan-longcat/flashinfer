/*
 * Copyright (c) 2024 by FlashInfer team.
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
#include <flashinfer/sampling.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;

using tvm::ffi::Optional;

void softmax(TensorView workspace_buffer, TensorView logits, TensorView output,
             Optional<TensorView> maybe_temperature_arr, double temperature_val, bool enable_pdl) {
  CHECK_INPUT(workspace_buffer);
  CHECK_INPUT(logits);
  CHECK_INPUT(output);
  CHECK_DIM(2, logits);  // logits: (batch_size, vocab_size)
  unsigned int batch_size = logits.size(0);
  unsigned int vocab_size = logits.size(1);

  bool has_temperature_arr = maybe_temperature_arr.has_value();

  cudaSetDevice(logits.device().device_id);
  auto stream = get_stream(logits.device());
  cudaError_t status = sampling::OnlineSoftmax<float>(
      static_cast<float*>(logits.data_ptr()), static_cast<float*>(output.data_ptr()), batch_size,
      vocab_size,
      has_temperature_arr ? static_cast<float*>(maybe_temperature_arr.value().data_ptr()) : nullptr,
      temperature_val, workspace_buffer.data_ptr(),
      get_element_size(workspace_buffer) * workspace_buffer.size(0), enable_pdl, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "OnlineSoftmax failed with error code " << cudaGetErrorString(status);
}

void sampling_from_logits(TensorView logits, TensorView output, Optional<TensorView> maybe_indices,
                          bool deterministic, uint64_t philox_seed, uint64_t philox_offset) {
  CHECK_INPUT(logits);
  CHECK_DIM(2, logits);  // logits: (batch_size, vocab_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = logits.size(1);

  cudaSetDevice(logits.device().device_id);
  auto stream = get_stream(logits.device());
  cudaError_t status = sampling::SamplingFromLogits(
      static_cast<float*>(logits.data_ptr()), static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices.value().data_ptr()) : nullptr,
      batch_size, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "SamplingFromLogits failed with error code " << cudaGetErrorString(status);
}

void sampling_from_probs(TensorView probs, TensorView output, Optional<TensorView> maybe_indices,
                         bool deterministic, uint64_t philox_seed, uint64_t philox_offset) {
  CHECK_INPUT(probs);
  CHECK_DIM(2, probs);  // probs: (batch_size, vocab_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);

  cudaSetDevice(probs.device().device_id);
  auto stream = get_stream(probs.device());
  cudaError_t status = sampling::SamplingFromProb(
      static_cast<float*>(probs.data_ptr()), static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices.value().data_ptr()) : nullptr,
      batch_size, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "SamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void top_p_sampling_from_probs(TensorView probs, TensorView output,
                               Optional<TensorView> maybe_indices,
                               Optional<TensorView> maybe_top_p_arr, double top_p_val,
                               bool deterministic, uint64_t philox_seed, uint64_t philox_offset) {
  CHECK_INPUT(probs);
  CHECK_DIM(2, probs);  // probs: (batch_size, vocab_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);
  bool has_top_p_arr = maybe_top_p_arr.has_value();

  cudaSetDevice(probs.device().device_id);
  auto stream = get_stream(probs.device());
  cudaError_t status = sampling::TopPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()), static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices.value().data_ptr()) : nullptr,
      has_top_p_arr ? static_cast<float*>(maybe_top_p_arr.value().data_ptr()) : nullptr, batch_size,
      top_p_val, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopPSamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void top_k_sampling_from_probs(TensorView probs, TensorView output,
                               Optional<TensorView> maybe_indices,
                               Optional<TensorView> maybe_top_k_arr, int64_t top_k_val,
                               bool deterministic, uint64_t philox_seed, uint64_t philox_offset) {
  CHECK_INPUT(probs);
  CHECK_INPUT(output);
  CHECK_DEVICE(output, probs);
  CHECK_DIM(2, probs);   // probs: (batch_size, vocab_size)
  CHECK_DIM(1, output);  // output: (batch_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);
  bool has_top_k_arr = maybe_top_k_arr.has_value();

  cudaSetDevice(probs.device().device_id);
  auto stream = get_stream(probs.device());
  cudaError_t status = sampling::TopKSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()), static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices.value().data_ptr()) : nullptr,
      has_top_k_arr ? static_cast<float*>(maybe_top_k_arr.value().data_ptr()) : nullptr, batch_size,
      top_k_val, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKSamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void min_p_sampling_from_probs(TensorView probs, TensorView output,
                               Optional<TensorView> maybe_indices,
                               Optional<TensorView> maybe_min_p_arr, double min_p_val,
                               bool deterministic, uint64_t philox_seed, uint64_t philox_offset) {
  CHECK_INPUT(probs);
  CHECK_INPUT(output);
  CHECK_DEVICE(output, probs);
  CHECK_DIM(2, probs);   // probs: (batch_size, vocab_size)
  CHECK_DIM(1, output);  // output: (batch_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);
  bool has_min_p_arr = maybe_min_p_arr.has_value();
  if (has_min_p_arr){
    TVM_FFI_ICHECK_EQ(maybe_min_p_arr.value().dtype(), dl_float32);
  }
  if (maybe_indices.has_value()){
    TVM_FFI_ICHECK_EQ(maybe_indices.value().dtype(), dl_int32);
  }
  cudaSetDevice(probs.device().device_id);
  auto stream = get_stream(probs.device());
  cudaError_t status = sampling::MinPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()),
      has_min_p_arr ? static_cast<float*>(maybe_min_p_arr.value().data_ptr()) : nullptr,
      static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices.value().data_ptr()) : nullptr,
      batch_size, min_p_val, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "MinPSamplingFromProb failed with error code " << cudaGetErrorString(status);
}

void top_k_top_p_sampling_from_probs(TensorView probs, TensorView output,
                                     Optional<TensorView> maybe_indices,
                                     Optional<TensorView> maybe_top_k_arr, double top_k_val,
                                     Optional<TensorView> maybe_top_p_arr, double top_p_val,
                                     bool deterministic, uint64_t philox_seed,
                                     uint64_t philox_offset) {
  CHECK_INPUT(probs);
  CHECK_INPUT(output);
  CHECK_DEVICE(output, probs);
  CHECK_DIM(2, probs);   // probs: (batch_size, vocab_size)
  CHECK_DIM(1, output);  // output: (batch_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);
  bool has_top_k_arr = maybe_top_k_arr.has_value();
  bool has_top_p_arr = maybe_top_p_arr.has_value();

  cudaSetDevice(probs.device().device_id);
  auto stream = get_stream(probs.device());
  cudaError_t status = sampling::TopKTopPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()),
      has_top_k_arr ? static_cast<int*>(maybe_top_k_arr.value().data_ptr()) : nullptr,
      has_top_p_arr ? static_cast<float*>(maybe_top_p_arr.value().data_ptr()) : nullptr,
      static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices.value().data_ptr()) : nullptr,
      batch_size, top_k_val, top_p_val, vocab_size, deterministic, philox_seed, philox_offset,
      stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKTopPSamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void verify_chain_greedy(
    TensorView predicts,
    TensorView accept_index,
    TensorView accept_token_num,
    TensorView candidates,
    TensorView target_predict,
    uint64_t batch_size,
    uint64_t num_draft_tokens)
{
  int bs = static_cast<int>(batch_size);
  int draft_tokens = static_cast<int>(num_draft_tokens);
  TVM_FFI_ICHECK_EQ(bs, accept_index.size(0));
  TVM_FFI_ICHECK_EQ(draft_tokens, accept_index.size(1));
  TVM_FFI_ICHECK_EQ(bs, accept_token_num.size(0));
  TVM_FFI_ICHECK_EQ(bs, candidates.size(0));
  TVM_FFI_ICHECK_EQ(draft_tokens, candidates.size(1));
  TVM_FFI_ICHECK_EQ(bs, target_predict.size(0));
  TVM_FFI_ICHECK_EQ(predicts.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(accept_index.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(accept_token_num.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(candidates.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(target_predict.dtype(), dl_int64);

  auto stream = get_stream(predicts.device());
  cudaError_t status = sampling::VerifyChainGreedy(
    static_cast<int32_t*>(predicts.data_ptr()),
    static_cast<int32_t*>(accept_index.data_ptr()),
    static_cast<int32_t*>(accept_token_num.data_ptr()),
    static_cast<int32_t*>(candidates.data_ptr()),
    static_cast<int64_t*>(target_predict.data_ptr()),
    bs,
    draft_tokens,
    stream
  );
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "VerifyChainGreedy failed with error code " << cudaGetErrorString(status);
}

void chain_speculative_sampling(TensorView draft_probs, TensorView draft_token_ids,
                                TensorView target_probs, TensorView output_token_ids,
                                TensorView output_accepted_token_num,
                                TensorView output_emitted_draft_token_num, bool deterministic,
                                uint64_t philox_seed, uint64_t philox_offset) {
  CHECK_INPUT(draft_probs);
  CHECK_INPUT(draft_token_ids);
  CHECK_INPUT(target_probs);
  CHECK_DEVICE(draft_token_ids, draft_probs);
  CHECK_DEVICE(target_probs, draft_probs);
  CHECK_DIM(3, draft_probs);      // draft_probs: (batch_size, num_speculate_tokens, vocab_size)
  CHECK_DIM(2, draft_token_ids);  // draft_token_ids: (batch_size, num_speculate_tokens)
  CHECK_DIM(3, target_probs);  // target_probs: (batch_size, num_speculate_tokens + 1, vocab_size)
  unsigned int batch_size = draft_probs.size(0);
  unsigned int num_speculate_tokens = draft_probs.size(1);
  unsigned int vocab_size = draft_probs.size(2);
  TVM_FFI_ICHECK_EQ(batch_size, draft_token_ids.size(0));
  TVM_FFI_ICHECK_EQ(batch_size, target_probs.size(0));
  TVM_FFI_ICHECK_EQ(num_speculate_tokens + 1, target_probs.size(1));
  TVM_FFI_ICHECK_EQ(vocab_size, target_probs.size(2));
  TVM_FFI_ICHECK_EQ(batch_size, output_accepted_token_num.size(0));
  TVM_FFI_ICHECK_EQ(batch_size, output_emitted_draft_token_num.size(0));

  cudaSetDevice(draft_probs.device().device_id);
  auto stream = get_stream(draft_probs.device());
  cudaError_t status = sampling::ChainSpeculativeSampling<float, int>(
      static_cast<float*>(draft_probs.data_ptr()), static_cast<int*>(draft_token_ids.data_ptr()),
      static_cast<float*>(target_probs.data_ptr()), static_cast<int*>(output_token_ids.data_ptr()),
      static_cast<int*>(output_accepted_token_num.data_ptr()),
      static_cast<int*>(output_emitted_draft_token_num.data_ptr()), batch_size,
      num_speculate_tokens, vocab_size, deterministic, philox_seed, philox_offset, stream);

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "ChainSpeculativeSampling failed with error code " << cudaGetErrorString(status);
}

void chain_speculative_sampling_target_only(
    TensorView predicts,
    TensorView accept_index,
    TensorView accept_token_num,  // mutable
    TensorView candidates,
    TensorView uniform_samples,
    TensorView uniform_samples_for_final_sampling,
    TensorView target_probs,
    TensorView draft_probs,
    double threshold_single,
    double threshold_acc,
    bool deterministic
) {
  CHECK_INPUT(candidates);
  CHECK_INPUT(uniform_samples);
  CHECK_INPUT(uniform_samples_for_final_sampling);
  CHECK_INPUT(target_probs);
  auto device = target_probs.device();
  CHECK_DIM(1, predicts);
  CHECK_DIM(2, accept_index);
  CHECK_DIM(1, accept_token_num);
  CHECK_DIM(2, candidates);
  CHECK_DIM(2, uniform_samples);
  CHECK_DIM(3, target_probs);
  CHECK_DIM(3, draft_probs);
  unsigned int batch_size = uniform_samples.size(0);
  unsigned int num_draft_tokens = candidates.size(1);
  unsigned int vocab_size = target_probs.size(2);
  TVM_FFI_ICHECK_EQ(batch_size, candidates.size(0));
  TVM_FFI_ICHECK_EQ(batch_size, target_probs.size(0));
  TVM_FFI_ICHECK_EQ(num_draft_tokens, uniform_samples.size(1));
  TVM_FFI_ICHECK_EQ(num_draft_tokens, target_probs.size(1));
  TVM_FFI_ICHECK_EQ(vocab_size, target_probs.size(2));
  TVM_FFI_ICHECK_EQ(batch_size, accept_index.size(0));
  TVM_FFI_ICHECK_EQ(batch_size, accept_token_num.size(0));
  TVM_FFI_ICHECK_GE(threshold_single, 0);
  TVM_FFI_ICHECK_GE(1, threshold_single);
  TVM_FFI_ICHECK_GE(threshold_acc, 0);
  TVM_FFI_ICHECK_GE(1, threshold_acc);

  auto stream = get_stream(draft_probs.device());
  cudaError_t status = sampling::ChainSpeculativeSamplingTargetOnly<float, int32_t>(
      static_cast<int32_t*>(predicts.data_ptr()),
      static_cast<int32_t*>(accept_index.data_ptr()),
      static_cast<int32_t*>(accept_token_num.data_ptr()),
      static_cast<int32_t*>(candidates.data_ptr()),
      static_cast<float*>(uniform_samples.data_ptr()),
      static_cast<float*>(uniform_samples_for_final_sampling.data_ptr()),
      static_cast<float*>(target_probs.data_ptr()),
      static_cast<float*>(draft_probs.data_ptr()),
      static_cast<uint32_t>(batch_size),
      static_cast<uint32_t>(num_draft_tokens),
      static_cast<uint32_t>(vocab_size),
      static_cast<float>(threshold_single),
      static_cast<float>(threshold_acc),
      deterministic,
      stream);

    TVM_FFI_ICHECK(status == cudaSuccess)
      << "ChainSpeculativeSamplingTargetOnly failed with error code " << cudaGetErrorString(status);
}