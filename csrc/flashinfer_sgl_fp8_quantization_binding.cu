#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

void sgl_per_tensor_quant_fp8(TensorView input, TensorView output_q, TensorView output_s, bool is_static);
void sgl_per_token_group_quant_fp8(
    TensorView input,
    TensorView output_q,
    TensorView output_s,
    int64_t group_size,
    double eps,
    double fp8_min,
    double fp8_max,
    bool scale_ue8m0);
void sgl_per_token_group_quant_int8(
    TensorView input,
    TensorView output_q,
    TensorView output_s,
    int64_t group_size,
    double eps,
    double int8_min,
    double int8_max);
void sgl_per_token_quant_fp8(TensorView input, TensorView output_q, TensorView output_s);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(sgl_per_tensor_quant_fp8, sgl_per_tensor_quant_fp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(sgl_per_token_group_quant_fp8, sgl_per_token_group_quant_fp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(sgl_per_token_group_quant_int8, sgl_per_token_group_quant_int8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(sgl_per_token_quant_fp8, sgl_per_token_quant_fp8);

