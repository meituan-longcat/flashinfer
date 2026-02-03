#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

void fp8_blockwise_scaled_mm(
    TensorView out,
    TensorView mat_a,
    TensorView mat_b,
    TensorView scales_a,
    TensorView scales_b);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp8_blockwise_scaled_mm, fp8_blockwise_scaled_mm);

