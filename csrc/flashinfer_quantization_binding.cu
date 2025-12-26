/*
 * Copyright (c) 2023 by FlashInfer team.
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

void packbits(TensorView x, const std::string& bitorder, TensorView y);

void segment_packbits(TensorView x, TensorView input_indptr, TensorView output_indptr,
                      const std::string& bitorder, TensorView y);

void quant_1x128(TensorView mat_a, TensorView fp8_mat_a, TensorView scales_a,
                        TensorView problem_m_offsets, int64_t num_problems, int64_t max_shape_m,
                        int64_t max_shape_m_padded, int64_t shape_k);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(packbits, packbits);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(segment_packbits, segment_packbits);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(quant_1x128, quant_1x128);
