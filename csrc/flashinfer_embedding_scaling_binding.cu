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
#include "tvm_ffi_utils.h"

using tvm::ffi::Tensor;

void compute_n_gram_ids_v2(int64_t oe_n, int64_t oe_k, TensorView oe_weights, TensorView oe_mods,
                          TensorView exclusive_oe_embeder_size_sums, TensorView tokens,
                          TensorView exclusive_req_len_sums, TensorView oe_token_table,
                          TensorView row_indices, TensorView column_starts, TensorView n_gram_ids);

void update_token_table(TensorView tokens, TensorView oe_token_table, TensorView row_indices,
                        TensorView column_starts, TensorView req_lens, TensorView ignore_tokens);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(compute_n_gram_ids_v2, compute_n_gram_ids_v2);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(update_token_table, update_token_table);

