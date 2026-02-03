#include "tvm_ffi_utils.h"

void dsv3_router_gemm(TensorView output, TensorView mat_a, TensorView mat_b);
void dsv3_fused_a_gemm(TensorView output, TensorView mat_a, TensorView mat_b);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsv3_router_gemm, dsv3_router_gemm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsv3_fused_a_gemm, dsv3_fused_a_gemm);

