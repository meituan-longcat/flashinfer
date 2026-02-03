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

using tvm::ffi::Optional;

void fast_topk(TensorView score, TensorView indices, TensorView lengths, Optional<TensorView> row_starts_opt);

void fast_topk_no_row_starts(TensorView score, TensorView indices, TensorView lengths);

void fast_topk_transform_fused(TensorView score, TensorView lengths, TensorView dst_page_table, TensorView src_page_table,
                              TensorView cu_seqlens_q, Optional<TensorView> row_starts_opt);

void fast_topk_transform_fused_no_row_starts(
    TensorView score, TensorView lengths, TensorView dst_page_table, TensorView src_page_table, TensorView cu_seqlens_q);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk, fast_topk);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk_no_row_starts, fast_topk_no_row_starts);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk_transform_fused, fast_topk_transform_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk_transform_fused_no_row_starts, fast_topk_transform_fused_no_row_starts);

