// Adapted from
// https://github.com/vllm-project/vllm/blob/main/csrc/quantization/cutlass_w8a8/c3x/cutlass_gemm_caller.cuh

#pragma once

// clang-format off
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"

#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
// clang-format on

// NOTE:
// Do NOT include "tvm_ffi_utils.h" here.
// That header introduces a global `Tensor` alias (tvm::ffi::Tensor) which can
// make CUTLASS/CUTE's unqualified `Tensor` ambiguous in threadblock fusion
// visitors during template instantiation.
//
// We only need a small subset of TVM-FFI APIs for allocating workspace and
// retrieving the current CUDA stream.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include "dlpack/dlpack.h"

inline constexpr DLDataType fi_dl_uint8 = DLDataType{kDLUInt, 8, 1};

inline cudaStream_t fi_get_stream(DLDevice device) {
  return static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
}

inline tvm::ffi::Tensor fi_alloc_tensor(tvm::ffi::Shape shape, DLDataType dtype, DLDevice device) {
  return tvm::ffi::Tensor::FromEnvAlloc(TVMFFIEnvTensorAlloc, shape, dtype, device);
}

/**
 * Helper function for checking CUTLASS errors
 */
#define CUTLASS_CHECK(status)                                                             \
  {                                                                                       \
    cutlass::Status error = status;                                                       \
    TVM_FFI_ICHECK(error == cutlass::Status::kSuccess) << cutlassGetStatusString(error); \
  }

template <typename GemmKernel>
inline void cutlass_gemm_caller(
    DLDevice device,
    cute::Shape<int, int, int, int> prob_shape,
    typename GemmKernel::MainloopArguments mainloop_args,
    typename GemmKernel::EpilogueArguments epilogue_args,
    typename GemmKernel::TileSchedulerArguments scheduler = {}) {
  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device.device_id;
  {
    int sm_count = 0;
    cudaError_t status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.device_id);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "cudaDeviceGetAttribute(MultiProcessorCount) failed: " << cudaGetErrorString(status);
    hw_info.sm_count = sm_count;
  }

  typename GemmKernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, prob_shape, mainloop_args, epilogue_args, hw_info, scheduler};

  using GemmOp = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  GemmOp gemm_op;
  CUTLASS_CHECK(gemm_op.can_implement(args));

  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = fi_alloc_tensor({static_cast<int64_t>(workspace_size)}, fi_dl_uint8, device);

  auto stream = fi_get_stream(device);

  cutlass::Status status = gemm_op.run(args, workspace.data_ptr(), stream);
  CUTLASS_CHECK(status);
}

