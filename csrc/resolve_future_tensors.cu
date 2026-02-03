// Ported from sgl_kernel/csrc/speculative/resolve_future.cu
// JIT-only integration for FlashInfer (TVM-FFI).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

// CUDA kernel for resolving future objects in batch
// Each thread processes one element in the flattened tensor
template <typename scalar_t>
__global__ void resolve_future_kernel(
    const scalar_t* __restrict__ input,       // [spec_steps, bs, inner_size]
    const scalar_t* __restrict__ future_map,  // [spec_steps, future_map_size, inner_size]
    scalar_t* __restrict__ output,            // [spec_steps, bs, inner_size]
    const int32_t* __restrict__ indices,      // [bs]
    const int32_t total_elements,
    const int32_t bs,
    const int32_t inner_size,
    const int32_t spec_steps,
    const int32_t future_map_size) {
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total_elements) return;

  const int32_t inner_idx = tid % inner_size;
  const int32_t batch_idx = (tid / inner_size) % bs;
  const int32_t step_idx = tid / (inner_size * bs);

  const scalar_t input_val = input[tid];
  if (input_val < static_cast<scalar_t>(0)) {
    const int32_t future_idx = indices[batch_idx];
    const int32_t future_offset =
        step_idx * future_map_size * inner_size + future_idx * inner_size + inner_idx;
    output[tid] = future_map[future_offset];
  } else {
    output[tid] = input_val;
  }
}

template <typename scalar_t>
static void launch_resolve_future(
    const scalar_t* input,
    const scalar_t* future_map,
    scalar_t* output,
    const int32_t* indices,
    int64_t total_elements,
    int64_t bs,
    int64_t inner_size,
    int64_t spec_steps,
    int64_t future_map_size,
    cudaStream_t stream) {
  const int threads_per_block = 256;
  const int num_blocks = static_cast<int>((total_elements + threads_per_block - 1) / threads_per_block);
  resolve_future_kernel<scalar_t><<<num_blocks, threads_per_block, 0, stream>>>(
      input,
      future_map,
      output,
      indices,
      static_cast<int32_t>(total_elements),
      static_cast<int32_t>(bs),
      static_cast<int32_t>(inner_size),
      static_cast<int32_t>(spec_steps),
      static_cast<int32_t>(future_map_size));
}

void resolve_future_tensors(
    TensorView input,       // [spec_steps, bs, inner_size]
    TensorView future_map,  // [spec_steps, future_map_size, inner_size]
    TensorView output,      // [spec_steps, bs, inner_size]
    TensorView indices,     // [bs]
    int64_t spec_steps) {
  CHECK_CUDA(input);
  CHECK_CUDA(future_map);
  CHECK_CUDA(output);
  CHECK_CUDA(indices);
  CHECK_DEVICE(input, future_map);
  CHECK_DEVICE(input, output);
  CHECK_DEVICE(input, indices);

  TVM_FFI_ICHECK(indices.dtype() == dl_int32) << "indices must be int32";
  TVM_FFI_ICHECK(input.dtype() == future_map.dtype()) << "future_map dtype must match input";
  TVM_FFI_ICHECK(output.dtype() == input.dtype()) << "output dtype must match input";

  TVM_FFI_ICHECK(input.dim() >= 2) << "input must have dim>=2 (expected [spec_steps, bs, ...])";
  TVM_FFI_ICHECK(future_map.dim() >= 2) << "future_map must have dim>=2";
  TVM_FFI_ICHECK(output.dim() == input.dim()) << "output dim must match input dim";

  const int64_t bs = input.size(1);
  TVM_FFI_ICHECK_EQ(input.size(0), spec_steps) << "input.size(0) must equal spec_steps";
  TVM_FFI_ICHECK_EQ(output.size(0), spec_steps) << "output.size(0) must equal spec_steps";
  TVM_FFI_ICHECK_EQ(output.size(1), bs) << "output.size(1) must equal input bs";

  const int64_t total_elements = input.numel();
  const int64_t inner_size = total_elements / (spec_steps * bs);
  const int64_t future_map_size = future_map.size(1);

  // Basic consistency for future_map layout: [spec_steps, future_map_size, inner_size...]
  TVM_FFI_ICHECK_EQ(future_map.size(0), spec_steps) << "future_map.size(0) must equal spec_steps";
  TVM_FFI_ICHECK(indices.size(0) == bs) << "indices must have shape [bs]";

  auto device = input.device();
  cudaStream_t stream = get_stream(device);

  // Dispatch: match sgl_kernel's AT_DISPATCH_ALL_TYPES.
  if (input.dtype() == dl_int32) {
    launch_resolve_future<int32_t>(
        static_cast<const int32_t*>(input.data_ptr()),
        static_cast<const int32_t*>(future_map.data_ptr()),
        static_cast<int32_t*>(output.data_ptr()),
        static_cast<const int32_t*>(indices.data_ptr()),
        total_elements,
        bs,
        inner_size,
        spec_steps,
        future_map_size,
        stream);
  } else if (input.dtype() == dl_int64) {
    launch_resolve_future<int64_t>(
        static_cast<const int64_t*>(input.data_ptr()),
        static_cast<const int64_t*>(future_map.data_ptr()),
        static_cast<int64_t*>(output.data_ptr()),
        static_cast<const int32_t*>(indices.data_ptr()),
        total_elements,
        bs,
        inner_size,
        spec_steps,
        future_map_size,
        stream);
  } else if (input.dtype() == dl_float32) {
    launch_resolve_future<float>(
        static_cast<const float*>(input.data_ptr()),
        static_cast<const float*>(future_map.data_ptr()),
        static_cast<float*>(output.data_ptr()),
        static_cast<const int32_t*>(indices.data_ptr()),
        total_elements,
        bs,
        inner_size,
        spec_steps,
        future_map_size,
        stream);
  } else if (input.dtype() == dl_float16) {
    launch_resolve_future<half>(
        static_cast<const half*>(input.data_ptr()),
        static_cast<const half*>(future_map.data_ptr()),
        static_cast<half*>(output.data_ptr()),
        static_cast<const int32_t*>(indices.data_ptr()),
        total_elements,
        bs,
        inner_size,
        spec_steps,
        future_map_size,
        stream);
  } else if (input.dtype() == dl_bfloat16) {
    launch_resolve_future<nv_bfloat16>(
        static_cast<const nv_bfloat16*>(input.data_ptr()),
        static_cast<const nv_bfloat16*>(future_map.data_ptr()),
        static_cast<nv_bfloat16*>(output.data_ptr()),
        static_cast<const int32_t*>(indices.data_ptr()),
        total_elements,
        bs,
        inner_size,
        spec_steps,
        future_map_size,
        stream);
  } else {
    TVM_FFI_ICHECK(false) << "Unsupported input dtype for resolve_future_tensors";
  }

  {
    cudaError_t status = cudaGetLastError();
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "resolve_future_tensors kernel launch failed: " << cudaGetErrorString(status);
  }
}

