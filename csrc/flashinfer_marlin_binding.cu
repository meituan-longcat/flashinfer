#include "tvm_ffi_utils.h"

void gptq_marlin_repack(TensorView out, TensorView b_q_weight, TensorView perm, int64_t size_k, int64_t size_n, int64_t num_bits);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gptq_marlin_repack, gptq_marlin_repack);

