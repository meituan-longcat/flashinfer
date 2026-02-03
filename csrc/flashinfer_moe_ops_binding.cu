#include "tvm_ffi_utils.h"

// Declarations from CUDA translation units.
void topk_softmax(TensorView topk_weights, TensorView topk_indices, TensorView gating_output, bool renormalize);
void moe_fused_gate(
    TensorView input,
    TensorView bias,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    TensorView output,
    TensorView indices);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(topk_softmax, topk_softmax);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_fused_gate, moe_fused_gate);

