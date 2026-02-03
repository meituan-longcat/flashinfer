// Ported from sgl_kernel/csrc/gemm/int8_gemm_kernel.cu
// JIT-only integration for FlashInfer (TVM-FFI).

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/epilogue_with_visitor.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/default_epilogue.hpp>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>

#include "tvm_ffi_utils.h"

#include "sgl_cutlass_extensions/epilogue/epilogue_per_row_per_col_scale.h"
#include "sgl_cutlass_extensions/gemm/gemm_universal_base_compat.h"
#include "sgl_cutlass_extensions/gemm/gemm_with_epilogue_visitor.h"

using namespace cute;
using tvm::ffi::Optional;

inline int get_sm_version() {
  int device{-1};
  {
    cudaError_t status = cudaGetDevice(&device);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "cudaGetDevice failed: " << cudaGetErrorString(status);
  }
  int sm_major = 0;
  int sm_minor = 0;
  {
    cudaError_t status = cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "cudaDeviceGetAttribute(ComputeCapabilityMajor) failed: " << cudaGetErrorString(status);
  }
  {
    cudaError_t status = cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, device);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "cudaDeviceGetAttribute(ComputeCapabilityMinor) failed: " << cudaGetErrorString(status);
  }
  return sm_major * 10 + sm_minor;
}

template <
    typename ElementOutput,
    typename ArchTag,
    typename ThreadblockShape,
    typename WarpShape,
    typename InstructionShape,
    int NumStages>
void cutlass_int8_scaled_mm(
    DLDevice device,
    void* out,
    void const* mat_a,
    void const* mat_b,
    void const* scales_a,
    void const* scales_b,
    void const* bias,
    int64_t lda,
    int64_t ldb,
    int64_t ldd,
    int m,
    int n,
    int k) {
  using ElementAccumulator = int32_t;
  using ElementCompute = float;
  using ElementInputA = int8_t;
  using ElementInputB = int8_t;

  using OperatorClass = cutlass::arch::OpClassTensorOp;
  using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;

  using DefaultGemmConf = cutlass::gemm::device::DefaultGemmConfiguration<
      OperatorClass, ArchTag, ElementInputA, ElementInputB, ElementOutput, ElementCompute>;
  using EpilogueOutputOp = typename DefaultGemmConf::EpilogueOutputOp;

  using GemmKernel_ = typename cutlass::gemm::kernel::DefaultGemm<
      ElementInputA,
      cutlass::layout::RowMajor,
      DefaultGemmConf::kAlignmentA,
      ElementInputB,
      cutlass::layout::ColumnMajor,
      DefaultGemmConf::kAlignmentB,
      ElementOutput,
      cutlass::layout::RowMajor,
      ElementAccumulator,
      OperatorClass,
      ArchTag,
      ThreadblockShape,
      WarpShape,
      InstructionShape,
      EpilogueOutputOp,
      ThreadblockSwizzle,
      NumStages,
      true,
      typename DefaultGemmConf::Operator>::GemmKernel;

  using AlphaColTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<
      cutlass::epilogue::threadblock::OutputTileOptimalThreadMap<
          typename GemmKernel_::Epilogue::OutputTileIterator::ThreadMap::Shape,
          typename GemmKernel_::Epilogue::OutputTileIterator::ThreadMap::Count,
          GemmKernel_::Epilogue::OutputTileIterator::ThreadMap::kThreads,
          GemmKernel_::Epilogue::OutputTileIterator::kElementsPerAccess,
          cutlass::sizeof_bits<ElementOutput>::value>,
      ElementCompute>;

  using EpilogueVisitor = typename cutlass::epilogue::threadblock::EpilogueVisitorPerRowPerCol<
      ThreadblockShape,
      GemmKernel_::kThreadCount,
      AlphaColTileIterator,
      typename GemmKernel_::Epilogue::OutputTileIterator,
      ElementAccumulator,
      ElementCompute,
      EpilogueOutputOp>;

  using Epilogue = typename cutlass::epilogue::threadblock::EpilogueWithVisitorFromExistingEpilogue<
      EpilogueVisitor,
      typename GemmKernel_::Epilogue>::Epilogue;

  using GemmKernel =
      cutlass::gemm::kernel::GemmWithEpilogueVisitor<typename GemmKernel_::Mma, Epilogue, ThreadblockSwizzle>;

  using Gemm = cutlass::gemm::device::GemmUniversalBaseCompat<GemmKernel>;

  Gemm gemm_op;

  auto a_ptr = static_cast<ElementInputA const*>(mat_a);
  auto b_ptr = static_cast<ElementInputB const*>(mat_b);
  auto o_ptr = static_cast<ElementOutput*>(out);

  auto a_s_ptr = static_cast<ElementCompute const*>(scales_a);
  auto b_s_ptr = static_cast<ElementCompute const*>(scales_b);

  auto bias_ptr = static_cast<ElementOutput const*>(bias);
  int64_t ldc = 0;

  typename EpilogueOutputOp::Params linearScalingParams;
  typename EpilogueVisitor::Arguments visitor_args{linearScalingParams};

  typename Gemm::Arguments args{
      {m, n, k},
      {const_cast<ElementInputA*>(a_ptr), lda},
      {const_cast<ElementInputB*>(b_ptr), ldb},
      {const_cast<ElementCompute*>(b_s_ptr), 0},
      {const_cast<ElementCompute*>(a_s_ptr), 0},
      {const_cast<ElementOutput*>(bias_ptr), ldc},
      {o_ptr, ldd},
      visitor_args};

  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = alloc_tensor({static_cast<int64_t>(workspace_size)}, dl_uint8, device);
  auto stream = get_stream(device);

  auto can_implement = gemm_op.can_implement(args);
  TVM_FFI_ICHECK(can_implement == cutlass::Status::kSuccess)
      << "gemm cannot implement, error: " << cutlassGetStatusString(can_implement);

  auto status = gemm_op(args, workspace.data_ptr(), stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess) << "gemm execution failed, error: " << cutlassGetStatusString(status);
}

template <typename ElementOutput, typename ArchTag, typename InstructionShape>
void sm75_dispatch_shape(
    DLDevice device,
    void* out,
    void const* mat_a,
    void const* mat_b,
    void const* scales_a,
    void const* scales_b,
    void const* bias,
    int64_t lda,
    int64_t ldb,
    int64_t ldd,
    int m,
    int n,
    int k) {
  if (m <= 32) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<32, 128, 64>, cutlass::gemm::GemmShape<32, 64, 64>,
                           InstructionShape, 2>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (m <= 64) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 2>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (m <= 256) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 128>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 2>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 2>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  }
}

template <typename ElementOutput, typename ArchTag, typename InstructionShape>
void sm80_dispatch_shape(
    DLDevice device,
    void* out,
    void const* mat_a,
    void const* mat_b,
    void const* scales_a,
    void const* scales_b,
    void const* bias,
    int64_t lda,
    int64_t ldb,
    int64_t ldd,
    int m,
    int n,
    int k) {
  if (m <= 16) {
    if (n <= 4096) {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>,
                             InstructionShape, 6>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    } else {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>,
                             InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    }
  } else if (m <= 32) {
    if (n <= 4096) {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<32, 64, 64>,
                             InstructionShape, 6>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    } else {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<32, 64, 64>,
                             InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    }
  } else if (m <= 64) {
    if (n <= 4096) {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<64, 64, 128>, cutlass::gemm::GemmShape<32, 64, 64>,
                             InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    } else {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<64, 64, 64>,
                             InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    }
  } else if (m <= 128 && n < 8192) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  }
}

template <typename ElementOutput, typename ArchTag, typename InstructionShape>
void sm89_dispatch_shape(
    DLDevice device,
    void* out,
    void const* mat_a,
    void const* mat_b,
    void const* scales_a,
    void const* scales_b,
    void const* bias,
    int64_t lda,
    int64_t ldb,
    int64_t ldd,
    int m,
    int n,
    int k) {
  if (m <= 16) {
    if (n <= 8192) {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>,
                             InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    } else {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<16, 128, 128>, cutlass::gemm::GemmShape<16, 64, 64>,
                             InstructionShape, 4>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    }
  } else if (m <= 32) {
    if (n <= 8192) {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>,
                             InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    } else {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<32, 128, 128>, cutlass::gemm::GemmShape<32, 64, 64>,
                             InstructionShape, 4>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    }
  } else if (m <= 64) {
    if (n <= 8192) {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<64, 64, 128>, cutlass::gemm::GemmShape<32, 64, 64>,
                             InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    } else {
      cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<32, 64, 64>,
                             InstructionShape, 4>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
    }
  } else if (m <= 128 && n <= 8192) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 64, 128>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 4>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (m <= 128 && n <= 16384) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 128>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 3>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (m <= 128) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<64, 64, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 3>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (m <= 256 && n <= 4096) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 64, 128>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 4>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (m <= 256 && n <= 8192) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 4>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (m <= 256) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<256, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 3>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (n <= 4096) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (n <= 8192) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else if (n <= 16384) {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<256, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 3>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  } else {
    cutlass_int8_scaled_mm<ElementOutput, ArchTag, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                           InstructionShape, 5>(device, out, mat_a, mat_b, scales_a, scales_b, bias, lda, ldb, ldd, m, n, k);
  }
}

#if defined CUDA_VERSION && CUDA_VERSION >= 12000
template <typename ElementOutput, typename TileShape, typename ClusterShape, typename MainloopScheduleType, bool WithBias>
void cutlass_int8_scaled_mm_sm90(
    DLDevice device,
    void* out,
    void const* mat_a,
    void const* mat_b,
    void const* scales_a,
    void const* scales_b,
    void const* bias,
    int m,
    int n,
    int k) {
  using ArchTag = cutlass::arch::Sm90;

  using ElementAccumulator = int32_t;
  using ElementCompute = float;
  using ElementInputA = int8_t;
  using ElementInputB = int8_t;

  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementInputA>::value;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementInputB>::value;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementOutput>::value;
  static constexpr int AlignmentOutput = 128 / cutlass::sizeof_bits<ElementOutput>::value;

  using OperatorClass = cutlass::arch::OpClassTensorOp;

  using EpilogueScheduleType = cutlass::epilogue::TmaWarpSpecialized;
  using TileSchedulerType = cutlass::gemm::PersistentScheduler;

  using XScale = cutlass::epilogue::fusion::Sm90ColBroadcast<
      0,
      TileShape,
      ElementCompute,
      ElementCompute,
      Stride<Int<1>, Int<0>, Int<0>>>;

  using WScale = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0,
      TileShape,
      ElementCompute,
      ElementCompute,
      Stride<Int<0>, Int<1>, Int<0>>>;

  using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0,
      TileShape,
      ElementOutput,
      ElementOutput,
      Stride<Int<0>, Int<1>, Int<0>>>;

  using Accum = cutlass::epilogue::fusion::Sm90AccFetch;

  using Compute0 = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiplies,
      ElementCompute,
      ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute0 = cutlass::epilogue::fusion::Sm90EVT<Compute0, WScale, Accum>;

  using Compute1 = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiplies,
      ElementOutput,
      ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute1 = cutlass::epilogue::fusion::Sm90EVT<Compute1, XScale, EVTCompute0>;

  using ComputeWithBias = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiply_add,
      ElementOutput,
      ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTComputeWithBias = cutlass::epilogue::fusion::Sm90EVT<ComputeWithBias, XScale, EVTCompute0, Bias>;

  using EpilogueEVT = typename cutlass::platform::conditional<WithBias, EVTComputeWithBias, EVTCompute1>::type;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      TileShape,
      ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementCompute,
      ElementOutput,
      cutlass::layout::RowMajor,
      AlignmentC,
      ElementOutput,
      cutlass::layout::RowMajor,
      AlignmentOutput,
      EpilogueScheduleType,
      EpilogueEVT>::CollectiveOp;

  using Stages = cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
      sizeof(typename CollectiveEpilogue::SharedStorage))>;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementInputA,
      cutlass::layout::RowMajor,
      AlignmentA,
      ElementInputB,
      cutlass::layout::ColumnMajor,
      AlignmentB,
      ElementAccumulator,
      TileShape,
      ClusterShape,
      Stages,
      MainloopScheduleType>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      TileSchedulerType>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  Gemm gemm_op;

  auto a_ptr = static_cast<ElementInputA const*>(mat_a);
  auto b_ptr = static_cast<ElementInputB const*>(mat_b);
  auto o_ptr = static_cast<ElementOutput*>(out);

  auto a_s_ptr = static_cast<ElementCompute const*>(scales_a);
  auto b_s_ptr = static_cast<ElementCompute const*>(scales_b);

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, make_shape(m, k, 1));
  StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, make_shape(n, k, 1));
  StrideC stride_c;
  StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, make_shape(m, n, 1));

  typename Gemm::Arguments args = {
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {const_cast<ElementInputA*>(a_ptr), stride_a, const_cast<ElementInputB*>(b_ptr), stride_b},
      {{}, nullptr, stride_c, o_ptr, stride_d}};

  if constexpr (WithBias) {
    TVM_FFI_ICHECK(bias != nullptr);
    auto bias_ptr = static_cast<ElementOutput const*>(bias);
    args.epilogue.thread = {
        {const_cast<ElementCompute*>(a_s_ptr)},
        {{const_cast<ElementCompute*>(b_s_ptr)}, {}, {}},
        {const_cast<ElementOutput*>(bias_ptr)},
        {},
    };
  } else {
    args.epilogue.thread = {
        {const_cast<ElementCompute*>(a_s_ptr)},
        {{const_cast<ElementCompute*>(b_s_ptr)}, {}, {}},
        {},
    };
  }

  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = alloc_tensor({static_cast<int64_t>(workspace_size)}, dl_uint8, device);
  auto stream = get_stream(device);

  auto can_implement = gemm_op.can_implement(args);
  TVM_FFI_ICHECK(can_implement == cutlass::Status::kSuccess) << cutlassGetStatusString(can_implement);

  auto status = gemm_op.run(args, workspace.data_ptr(), stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess) << cutlassGetStatusString(status);
}

template <typename ElementOutput, typename TileShape, typename ClusterShape, typename MainloopScheduleType>
void sm90_dispatch_bias(
    DLDevice device,
    void* out,
    void const* mat_a,
    void const* mat_b,
    void const* scales_a,
    void const* scales_b,
    void const* bias,
    int m,
    int n,
    int k) {
  if (bias != nullptr) {
    cutlass_int8_scaled_mm_sm90<ElementOutput, TileShape, ClusterShape, MainloopScheduleType, true>(
        device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
  } else {
    cutlass_int8_scaled_mm_sm90<ElementOutput, TileShape, ClusterShape, MainloopScheduleType, false>(
        device, out, mat_a, mat_b, scales_a, scales_b, nullptr, m, n, k);
  }
}

template <typename ElementOutput>
void sm90_dispatch_shape(
    DLDevice device,
    void* out,
    void const* mat_a,
    void const* mat_b,
    void const* scales_a,
    void const* scales_b,
    void const* bias,
    int m,
    int n,
    int k) {
  if (m <= 32) {
    if (n < 8192) {
      return sm90_dispatch_bias<ElementOutput, cute::Shape<cute::_64, cute::_64, cute::_128>,
                                cute::Shape<cute::_1, cute::_8, cute::_1>, cutlass::gemm::KernelTmaWarpSpecialized>(
          device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
    } else {
      return sm90_dispatch_bias<ElementOutput, cute::Shape<cute::_64, cute::_128, cute::_128>,
                                cute::Shape<cute::_1, cute::_8, cute::_1>, cutlass::gemm::KernelTmaWarpSpecialized>(
          device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
    }
  } else if (m <= 64) {
    if (n < 8192) {
      return sm90_dispatch_bias<ElementOutput, cute::Shape<cute::_64, cute::_64, cute::_128>,
                                cute::Shape<cute::_1, cute::_4, cute::_1>, cutlass::gemm::KernelTmaWarpSpecialized>(
          device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
    } else {
      return sm90_dispatch_bias<ElementOutput, cute::Shape<cute::_64, cute::_64, cute::_256>,
                                cute::Shape<cute::_1, cute::_1, cute::_1>, cutlass::gemm::KernelTmaWarpSpecialized>(
          device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
    }
  } else if (m <= 128) {
    if (n <= 4096) {
      return sm90_dispatch_bias<ElementOutput, cute::Shape<cute::_64, cute::_64, cute::_128>,
                                cute::Shape<cute::_2, cute::_1, cute::_1>, cutlass::gemm::KernelTmaWarpSpecialized>(
          device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
    } else {
      return sm90_dispatch_bias<ElementOutput, cute::Shape<cute::_64, cute::_128, cute::_128>,
                                cute::Shape<cute::_2, cute::_1, cute::_1>, cutlass::gemm::KernelTmaWarpSpecialized>(
          device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
    }
  } else {
    return sm90_dispatch_bias<ElementOutput, cute::Shape<cute::_128, cute::_128, cute::_128>,
                              cute::Shape<cute::_2, cute::_1, cute::_1>,
                              cutlass::gemm::KernelTmaWarpSpecializedPingpong>(
        device, out, mat_a, mat_b, scales_a, scales_b, bias, m, n, k);
  }
}
#endif  // CUDA_VERSION >= 12000

void int8_scaled_mm(
    TensorView out,
    TensorView mat_a,
    TensorView mat_b,
    TensorView scales_a,
    TensorView scales_b,
    Optional<TensorView> bias) {
  CHECK_CUDA(mat_a);
  CHECK_CUDA(mat_b);
  CHECK_CUDA(scales_a);
  CHECK_CUDA(scales_b);
  CHECK_CUDA(out);

  CHECK_DIM(2, mat_a);
  CHECK_DIM(2, mat_b);
  CHECK_DIM(1, scales_a);
  CHECK_DIM(1, scales_b);
  CHECK_DIM(2, out);

  CHECK_DEVICE(mat_a, mat_b);
  CHECK_DEVICE(mat_a, scales_a);
  CHECK_DEVICE(mat_a, scales_b);
  CHECK_DEVICE(mat_a, out);

  CHECK_LAST_DIM_CONTIGUOUS(mat_a);
  TVM_FFI_ICHECK_EQ(mat_b.stride(0), 1) << "mat_b must be a column major tensor (stride(0)==1)";

  CHECK_INPUT_TYPE(mat_a, dl_int8);
  CHECK_INPUT_TYPE(mat_b, dl_int8);
  CHECK_INPUT_TYPE(scales_a, dl_float32);
  CHECK_INPUT_TYPE(scales_b, dl_float32);

  TVM_FFI_ICHECK(out.dtype() == dl_float16 || out.dtype() == dl_bfloat16)
      << "out must be float16 or bfloat16";

  CHECK_CONTIGUOUS(scales_a);
  CHECK_CONTIGUOUS(scales_b);
  CHECK_CONTIGUOUS(out);

  int m = static_cast<int>(mat_a.size(0));
  int k = static_cast<int>(mat_a.size(1));
  int k2 = static_cast<int>(mat_b.size(0));
  int n = static_cast<int>(mat_b.size(1));
  TVM_FFI_ICHECK_EQ(k, k2) << "mat_a and mat_b shapes cannot be multiplied";

  TVM_FFI_ICHECK((k % 16) == 0) << "mat_a.size(1) must be multiple of 16 for memory alignment";
  TVM_FFI_ICHECK((k2 % 16) == 0) << "mat_b.size(0) must be multiple of 16 for memory alignment";
  TVM_FFI_ICHECK((n % 8) == 0) << "mat_b.size(1) must be multiple of 8 for memory alignment";

  TVM_FFI_ICHECK_EQ(scales_a.numel(), mat_a.size(0)) << "size of scales_a is not matched";
  TVM_FFI_ICHECK_EQ(scales_b.numel(), mat_b.size(1)) << "size of scales_b is not matched";

  TVM_FFI_ICHECK_EQ(out.size(0), mat_a.size(0));
  TVM_FFI_ICHECK_EQ(out.size(1), mat_b.size(1));

  void const* bias_ptr = nullptr;
  if (bias.has_value()) {
    auto b = bias.value();
    CHECK_CUDA(b);
    CHECK_DIM(1, b);
    CHECK_DEVICE(mat_a, b);
    CHECK_CONTIGUOUS(b);
    TVM_FFI_ICHECK_EQ(b.numel(), mat_b.size(1)) << "size of bias is not matched";
    TVM_FFI_ICHECK(encode_dlpack_dtype(b.dtype()) == encode_dlpack_dtype(out.dtype()))
        << "bias dtype must match output dtype";
    bias_ptr = b.data_ptr();
  }

  auto device = mat_a.device();
  int sm_version = get_sm_version();

  int64_t lda = mat_a.stride(0);
  int64_t ldb = mat_b.stride(1);
  int64_t ldd = out.stride(0);

  if (sm_version >= 75 && sm_version < 80) {
    // SM75 only supports fp16 output in sgl_kernel.
    TVM_FFI_ICHECK(out.dtype() == dl_float16) << "out must be float16 for SM75";
    sm75_dispatch_shape<cutlass::half_t, cutlass::arch::Sm75, cutlass::gemm::GemmShape<8, 8, 16>>(
        device,
        out.data_ptr(),
        mat_a.data_ptr(),
        mat_b.data_ptr(),
        scales_a.data_ptr(),
        scales_b.data_ptr(),
        bias_ptr,
        lda,
        ldb,
        ldd,
        m,
        n,
        k);
    return;
  } else if (sm_version >= 80 && sm_version < 90) {
    // sm86/sm89 has a much smaller shared memory size (100K) than sm80 (160K)
    if (sm_version == 86 || sm_version == 89) {
      if (out.dtype() == dl_bfloat16) {
        sm89_dispatch_shape<cutlass::bfloat16_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
            device,
            out.data_ptr(),
            mat_a.data_ptr(),
            mat_b.data_ptr(),
            scales_a.data_ptr(),
            scales_b.data_ptr(),
            bias_ptr,
            lda,
            ldb,
            ldd,
            m,
            n,
            k);
      } else {
        sm89_dispatch_shape<cutlass::half_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
            device,
            out.data_ptr(),
            mat_a.data_ptr(),
            mat_b.data_ptr(),
            scales_a.data_ptr(),
            scales_b.data_ptr(),
            bias_ptr,
            lda,
            ldb,
            ldd,
            m,
            n,
            k);
      }
    } else {
      if (out.dtype() == dl_bfloat16) {
        sm80_dispatch_shape<cutlass::bfloat16_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
            device,
            out.data_ptr(),
            mat_a.data_ptr(),
            mat_b.data_ptr(),
            scales_a.data_ptr(),
            scales_b.data_ptr(),
            bias_ptr,
            lda,
            ldb,
            ldd,
            m,
            n,
            k);
      } else {
        sm80_dispatch_shape<cutlass::half_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
            device,
            out.data_ptr(),
            mat_a.data_ptr(),
            mat_b.data_ptr(),
            scales_a.data_ptr(),
            scales_b.data_ptr(),
            bias_ptr,
            lda,
            ldb,
            ldd,
            m,
            n,
            k);
      }
    }
    return;
  } else if (sm_version == 90) {
#if defined CUDA_VERSION && CUDA_VERSION >= 12000
    // cutlass 3.x
    if (out.dtype() == dl_bfloat16) {
      sm90_dispatch_shape<cutlass::bfloat16_t>(
          device, out.data_ptr(), mat_a.data_ptr(), mat_b.data_ptr(), scales_a.data_ptr(), scales_b.data_ptr(),
          bias_ptr, m, n, k);
    } else {
      sm90_dispatch_shape<cutlass::half_t>(
          device, out.data_ptr(), mat_a.data_ptr(), mat_b.data_ptr(), scales_a.data_ptr(), scales_b.data_ptr(),
          bias_ptr, m, n, k);
    }
    return;
#else
    // fallback to cutlass 2.x (sm80 path)
    if (out.dtype() == dl_bfloat16) {
      sm80_dispatch_shape<cutlass::bfloat16_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          scales_a.data_ptr(),
          scales_b.data_ptr(),
          bias_ptr,
          lda,
          ldb,
          ldd,
          m,
          n,
          k);
    } else {
      sm80_dispatch_shape<cutlass::half_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          scales_a.data_ptr(),
          scales_b.data_ptr(),
          bias_ptr,
          lda,
          ldb,
          ldd,
          m,
          n,
          k);
    }
    return;
#endif
  }

  TVM_FFI_ICHECK(false) << "No implemented int8_scaled_mm for current compute capability: " << sm_version;
}

