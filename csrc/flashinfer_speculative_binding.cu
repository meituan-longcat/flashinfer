#include "tvm_ffi_utils.h"

void ngram_matching(
    TensorView context_tokens,
    TensorView context_lens,
    TensorView verified_tokens,
    TensorView accept_lengths,
    TensorView draft_tokens_output,
    int64_t ngram_min_n,
    int64_t ngram_max_n,
    int64_t batch_size,
    int64_t draft_token_num,
    int64_t max_context_len);

void resolve_future_tensors(
    TensorView input,
    TensorView future_map,
    TensorView output,
    TensorView indices,
    int64_t spec_steps);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(ngram_matching, ngram_matching);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(resolve_future_tensors, resolve_future_tensors);

