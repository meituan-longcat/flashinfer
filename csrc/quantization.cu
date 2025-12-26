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
#include <flashinfer/quantization.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;

void packbits(TensorView x, const std::string& bitorder, TensorView y) {
  CHECK_INPUT(x);
  auto device = x.device();
  TVM_FFI_ICHECK(bitorder == "big" || bitorder == "little") << "bitorder must be 'big' or 'little'";

  int64_t num_elements = x.numel();
  auto stream = get_stream(x.device());
  cudaError_t status = quantization::PackBits(
      static_cast<bool*>(x.data_ptr()), static_cast<uint8_t*>(y.data_ptr()), num_elements,
      bitorder == "big" ? quantization::BitOrder::kBig : quantization::BitOrder::kLittle, stream);

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "PackBits failed with error code " << cudaGetErrorString(status);
}

void segment_packbits(TensorView x, TensorView input_indptr, TensorView output_indptr,
                      const std::string& bitorder, TensorView y) {
  CHECK_INPUT(x);
  CHECK_INPUT(input_indptr);
  CHECK_INPUT(output_indptr);
  CHECK_DEVICE(input_indptr, x);
  CHECK_DEVICE(output_indptr, x);
  TVM_FFI_ICHECK(bitorder == "big" || bitorder == "little") << "bitorder must be 'big' or 'little'";
  unsigned int batch_size = input_indptr.size(0) - 1;
  TVM_FFI_ICHECK_EQ(output_indptr.size(0), batch_size + 1)
      << "output_indptr must be on the same device as x";

  auto stream = get_stream(x.device());
  cudaError_t status = quantization::SegmentPackBits(
      static_cast<bool*>(x.data_ptr()), static_cast<uint8_t*>(y.data_ptr()),
      static_cast<int32_t*>(input_indptr.data_ptr()),
      static_cast<int32_t*>(output_indptr.data_ptr()), batch_size,
      bitorder == "big" ? quantization::BitOrder::kBig : quantization::BitOrder::kLittle, stream);
}

void quant_1x128(TensorView mat_a, TensorView fp8_mat_a, TensorView scales_a,
                 TensorView problem_m_offsets, int64_t num_problems, int64_t max_shape_m,
                 int64_t max_shape_m_padded, int64_t shape_k) {
  auto stream = get_stream(mat_a.device());
  // CHECK DTYPES
  int64_t offset_dtype_code = encode_dlpack_dtype(problem_m_offsets.dtype());
  int64_t a_dtype_code = encode_dlpack_dtype(mat_a.dtype());
  int64_t fp8_mat_a_code = encode_dlpack_dtype(fp8_mat_a.dtype());
  int64_t scale_dtype_code = encode_dlpack_dtype(scales_a.dtype());
  TVM_FFI_ICHECK(offset_dtype_code == int32_code);
  TVM_FFI_ICHECK(a_dtype_code == bfloat16_code);
  TVM_FFI_ICHECK(fp8_mat_a_code == float8_e4m3fn_code);
  TVM_FFI_ICHECK(scale_dtype_code == float32_code);
  CHECK_CONTIGUOUS(mat_a);
  CHECK_CONTIGUOUS(fp8_mat_a);
  CHECK_CONTIGUOUS(problem_m_offsets);
  TVM_FFI_ICHECK(scales_a.stride(0) == 1 && scales_a.stride(1) == static_cast<int>(max_shape_m_padded)) << "scales_a should be Col-Major and 32 aligned per group";
  cudaError_t status = quantization::quant_1x128(
      static_cast<__nv_bfloat16*>(mat_a.data_ptr()),
      static_cast<__nv_fp8_e4m3*>(fp8_mat_a.data_ptr()), static_cast<float*>(scales_a.data_ptr()),
      static_cast<int32_t*>(problem_m_offsets.data_ptr()), static_cast<int>(num_problems),
      max_shape_m, max_shape_m_padded, static_cast<int>(shape_k), stream);
}
