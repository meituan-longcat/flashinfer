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

void run_device_plan_prefill_graph(TensorView plan_info, TensorView int_workspace_buffer, TensorView qo_indptr,
                                  TensorView kv_indptr, int64_t batch_size, int64_t num_kv_heads,
                                  int64_t gqa_group_size);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_device_plan_prefill_graph, run_device_plan_prefill_graph);

