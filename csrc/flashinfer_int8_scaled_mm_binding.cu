#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

void int8_scaled_mm(
    TensorView out,
    TensorView mat_a,
    TensorView mat_b,
    TensorView scales_a,
    TensorView scales_b,
    Optional<TensorView> bias);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(int8_scaled_mm, int8_scaled_mm);

