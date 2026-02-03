// Ported from sgl_kernel/csrc/gemm/fp8_gemm_kernel.cu (fp8_scaled_mm part)
// JIT-only integration for FlashInfer (TVM-FFI).

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/default_epilogue.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

#ifndef FLASHINFER_ENABLE_SM100
// Default off: avoid instantiating SM100 CUTLASS epilogue in this TU.
// tvm_ffi_utils.h introduces a global `Tensor` alias, which makes CUTLASS/CUTE's
// unqualified `Tensor` ambiguous during template instantiation in SM100 epilogue code.
#define FLASHINFER_ENABLE_SM100 0
#endif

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

inline constexpr uint32_t next_pow_2(uint32_t const num) {
  if (num <= 1) return num;
  return 1u << (CHAR_BIT * sizeof(num) - __builtin_clz(num - 1));
}

#if defined CUDA_VERSION && CUDA_VERSION >= 12040
template <
    typename ElementType,
    typename OutElementType,
    typename AccumElementType,
    typename CtaShape,
    typename WarpShape,
    int Stages,
    bool WithBias,
    typename FP8MathOperator = cutlass::arch::OpMultiplyAdd,
    template <typename...> typename EpilogueVisitor = cutlass::epilogue::threadblock::Sm80EVT,
    typename ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>
struct DeviceGemmFp8RowwiseSm89 {
  static_assert(std::is_same_v<ElementType, cutlass::float_e4m3_t>, "ElementType must be FP8(e4m3)");

  using ElementA = ElementType;
  using LayoutA = cutlass::layout::RowMajor;
  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

  using ElementB = ElementType;
  using LayoutB = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

  using ElementC = OutElementType;
  using LayoutC = cutlass::layout::RowMajor;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;

  using ElementOutput = OutElementType;
  using LayoutOutput = cutlass::layout::RowMajor;
  static constexpr int AlignmentOutput = 128 / cutlass::sizeof_bits<ElementOutput>::value;

  using ElementAccumulator = AccumElementType;
  using ElementComputeEpilogue = float;
  using ArchTag = cutlass::arch::Sm89;
  using OperatorClass = cutlass::arch::OpClassTensorOp;

  using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
  static constexpr int EVTEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::
      OutputTileThreadLayout<CtaShape, WarpShape, ElementC, AlignmentC, EVTEpilogueStages>;

  using accSrc = cutlass::epilogue::threadblock::VisitorAccFetch;

  using ComputeBScale = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies,
      ElementComputeEpilogue,
      ElementComputeEpilogue,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using bScaleSrc = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, ElementComputeEpilogue, cute::Stride<cute::_0, cute::_1, cute::_0>>;
  using EpilogueBScale = cutlass::epilogue::threadblock::Sm80EVT<ComputeBScale, accSrc, bScaleSrc>;

  using ComputeAScale = cutlass::epilogue::threadblock::
      VisitorCompute<cutlass::multiplies, ElementC, ElementComputeEpilogue, cutlass::FloatRoundStyle::round_to_nearest>;
  using aScaleSrc = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, ElementComputeEpilogue, cute::Stride<cute::_1, cute::_0, cute::_0>>;
  using EpilogueAScale = cutlass::epilogue::threadblock::Sm80EVT<ComputeAScale, EpilogueBScale, aScaleSrc>;

  using biasSrc = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, ElementOutput, cute::Stride<cute::_0, cute::_1, cute::_0>>;
  using ComputeAScaleWithBias = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiply_add,
      ElementC,
      ElementComputeEpilogue,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using EpilogueAScaleWithBias =
      cutlass::epilogue::threadblock::Sm80EVT<ComputeAScaleWithBias, EpilogueBScale, aScaleSrc, biasSrc>;

  using dTar = cutlass::epilogue::threadblock::VisitorAuxStore<OutputTileThreadMap,
                                                              ElementC,
                                                              cutlass::FloatRoundStyle::round_to_nearest,
                                                              cute::Stride<int64_t, cute::_1, cute::_0>>;
  using EpilogueStore = typename cutlass::platform::conditional<
      WithBias,
      cutlass::epilogue::threadblock::Sm80EVT<dTar, EpilogueAScaleWithBias>,
      cutlass::epilogue::threadblock::Sm80EVT<dTar, EpilogueAScale>>::type;

  using EpilogueOp = EpilogueStore;

  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementA,
      LayoutA,
      cutlass::ComplexTransform::kNone,
      AlignmentA,
      ElementB,
      LayoutB,
      cutlass::ComplexTransform::kNone,
      AlignmentB,
      ElementC,
      LayoutC,
      AlignmentC,
      ElementAccumulator,
      ElementComputeEpilogue,
      OperatorClass,
      ArchTag,
      CtaShape,
      WarpShape,
      InstructionShape,
      EpilogueOp,
      ThreadblockSwizzle,
      Stages,
      FP8MathOperator,
      EVTEpilogueStages>::GemmKernel;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename Gemm, bool WithBias>
typename Gemm::Arguments prepare_sm89_fp8_args(
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  using ElementT = typename Gemm::ElementA;
  using ElementOutput = typename Gemm::ElementD;
  using ElementComputeEpilogue = float;

  ElementT const* ptr_a = reinterpret_cast<ElementT const*>(a);
  ElementT const* ptr_b = reinterpret_cast<ElementT const*>(b);
  ElementOutput const* ptr_bias = nullptr;
  if constexpr (WithBias) {
    TVM_FFI_ICHECK(bias_ptr != nullptr);
    ptr_bias = reinterpret_cast<ElementOutput const*>(bias_ptr);
  }
  ElementOutput* ptr_d = reinterpret_cast<ElementOutput*>(out);
  ElementComputeEpilogue const* ptr_scales_a = reinterpret_cast<ElementComputeEpilogue const*>(scales_a);
  ElementComputeEpilogue const* ptr_scales_b = reinterpret_cast<ElementComputeEpilogue const*>(scales_b);

  typename Gemm::Arguments args(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k},
      1,
      {},
      ptr_a,
      ptr_b,
      nullptr,
      nullptr,
      m * k,
      n * k,
      m * n,
      m * n,
      lda,
      ldb,
      ldc,
      ldc);

  if constexpr (WithBias) {
    args.epilogue = {
        {
            {
                {},
                {ptr_scales_b, ElementComputeEpilogue(0), {cute::_0{}, cute::_1{}, cute::_0{}}},
                {},
            },
            {ptr_scales_a, ElementComputeEpilogue(0), {cute::_1{}, cute::_0{}, cute::_0{}}},
            {ptr_bias, ElementOutput(0), {cute::_0{}, cute::_1{}, cute::_0{}}},
            {},
        },
        {ptr_d, {n, cute::_1{}, cute::_0{}}}};
  } else {
    args.epilogue = {
        {
            {
                {},
                {ptr_scales_b, ElementComputeEpilogue(0), {cute::_0{}, cute::_1{}, cute::_0{}}},
                {},
            },
            {ptr_scales_a, ElementComputeEpilogue(0), {cute::_1{}, cute::_0{}, cute::_0{}}},
            {},
        },
        {ptr_d, {n, cute::_1{}, cute::_0{}}}};
  }
  return args;
}

template <typename Gemm, bool WithBias>
void launch_sm89_fp8_scaled_mm(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  auto args = prepare_sm89_fp8_args<Gemm, WithBias>(out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
  Gemm gemm_op;

  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = alloc_tensor({static_cast<int64_t>(workspace_size)}, dl_uint8, device);
  auto stream = get_stream(device);

  auto can_implement = gemm_op.can_implement(args);
  TVM_FFI_ICHECK(can_implement == cutlass::Status::kSuccess);

  auto status = gemm_op(args, workspace.data_ptr(), stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess);
}

template <typename OutType, typename CtaShape, typename WarpShape, int Stages>
void sm89_fp8_dispatch_bias(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  using ElementInput = cutlass::float_e4m3_t;
  using ElementOutput = OutType;
  using AccumElementType = float;
  if (bias_ptr != nullptr) {
    using Gemm = typename DeviceGemmFp8RowwiseSm89<
        ElementInput, ElementOutput, AccumElementType, CtaShape, WarpShape, Stages, true>::Gemm;
    return launch_sm89_fp8_scaled_mm<Gemm, true>(
        device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
  } else {
    using Gemm = typename DeviceGemmFp8RowwiseSm89<
        ElementInput, ElementOutput, AccumElementType, CtaShape, WarpShape, Stages, false>::Gemm;
    return launch_sm89_fp8_scaled_mm<Gemm, false>(
        device, out, a, b, scales_a, scales_b, nullptr, m, n, k, lda, ldb, ldc);
  }
}

template <typename OutType>
void sm89_fp8_dispatch_shape(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  if (m == 1) {
    if (n <= 8192) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 7>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 5>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    }
  } else if (m <= 16) {
    if (n <= 8192) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 4>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else if (n <= 16384) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 5>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 7>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    }
  } else if (m <= 64) {
    if (n <= 16384) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 7>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 7>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    }
  } else if (m <= 128) {
    if (n <= 8192) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<64, 64, 128>, cutlass::gemm::GemmShape<32, 64, 64>, 4>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else if (n <= 16384) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<64, 64, 128>, cutlass::gemm::GemmShape<32, 64, 64>, 5>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>, 5>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    }
  } else if (m <= 256) {
    if (n <= 8192) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<128, 64, 64>, cutlass::gemm::GemmShape<64, 32, 64>, 5>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else if (n <= 16384) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<64, 128, 64>, cutlass::gemm::GemmShape<64, 32, 64>, 7>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<128, 64, 128>, cutlass::gemm::GemmShape<64, 32, 128>, 4>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    }
  } else if (m <= 512) {
    if (n <= 16384) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 32, 64>, 2>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 32, 64>, 4>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    }
  } else {
    if (n <= 8192) {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 32, 64>, 3>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    } else {
      return sm89_fp8_dispatch_bias<OutType, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 32, 64>, 2>(
          device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k, lda, ldb, ldc);
    }
  }
}
#endif  // CUDA_VERSION >= 12040

#if defined CUDA_VERSION && CUDA_VERSION >= 12000
template <
    typename ElementType,
    typename OutElementType,
    typename AccumElementType,
    typename CTAShape,
    typename ClusterShape,
    typename MainloopScheduleType,
    typename EpilogueScheduleType,
    typename TileSchedulerType = void,
    bool WithBias = false>
struct DeviceGemmFp8RowwiseSm90 {
  static_assert(std::is_same_v<ElementType, cutlass::float_e4m3_t>, "ElementType must be FP8(e4m3)");

  using ElementA = ElementType;
  using LayoutA = cutlass::layout::RowMajor;
  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

  using ElementB = ElementType;
  using LayoutB = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

  using ElementC = void;
  using LayoutC = cutlass::layout::RowMajor;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<OutElementType>::value;

  using ElementOutput = OutElementType;
  using LayoutOutput = cutlass::layout::RowMajor;
  static constexpr int AlignmentOutput = 128 / cutlass::sizeof_bits<ElementOutput>::value;

  using ElementAccumulator = AccumElementType;
  using ElementCompute = float;
  using ElementComputeEpilogue = float;
  using ArchTag = cutlass::arch::Sm90;
  using OperatorClass = cutlass::arch::OpClassTensorOp;
  using TileShape = CTAShape;

  using StageCountType = cutlass::gemm::collective::StageCountAuto;

  using XScale = cutlass::epilogue::fusion::Sm90ColBroadcast<
      0,
      TileShape,
      ElementComputeEpilogue,
      ElementComputeEpilogue,
      cute::Stride<cute::Int<1>, cute::Int<0>, cute::Int<0>>>;

  using WScale = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0,
      TileShape,
      ElementComputeEpilogue,
      ElementComputeEpilogue,
      cute::Stride<cute::Int<0>, cute::Int<1>, cute::Int<0>>>;

  using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0,
      TileShape,
      ElementOutput,
      ElementOutput,
      cute::Stride<cute::Int<0>, cute::Int<1>, cute::Int<0>>>;

  using Accum = cutlass::epilogue::fusion::Sm90AccFetch;

  using Compute0 = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiplies,
      ElementComputeEpilogue,
      ElementComputeEpilogue,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute0 = cutlass::epilogue::fusion::Sm90EVT<Compute0, WScale, Accum>;

  using Compute1 = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiplies,
      ElementOutput,
      ElementComputeEpilogue,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute1 = cutlass::epilogue::fusion::Sm90EVT<Compute1, XScale, EVTCompute0>;

  using ComputeWithBias = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiply_add,
      ElementOutput,
      ElementComputeEpilogue,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTComputeWithBias = cutlass::epilogue::fusion::Sm90EVT<ComputeWithBias, XScale, EVTCompute0, Bias>;

  using EpilogueEVT = typename cutlass::platform::conditional<WithBias, EVTComputeWithBias, EVTCompute1>::type;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90,
      cutlass::arch::OpClassTensorOp,
      TileShape,
      ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementComputeEpilogue,
      ElementC,
      LayoutC,
      AlignmentC,
      ElementOutput,
      LayoutOutput,
      AlignmentOutput,
      cutlass::epilogue::TmaWarpSpecialized,
      EpilogueEVT>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementA,
      LayoutA,
      AlignmentA,
      ElementB,
      LayoutB,
      AlignmentB,
      ElementAccumulator,
      TileShape,
      ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopScheduleType>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      TileSchedulerType>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename Gemm, bool WithBias>
typename Gemm::Arguments prepare_sm90_fp8_args(
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int m,
    int n,
    int k) {
  using ElementT = typename Gemm::ElementA;
  using ElementOutput = typename Gemm::ElementD;
  using ElementComputeEpilogue = float;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  ElementT const* ptr_a = reinterpret_cast<ElementT const*>(a);
  ElementT const* ptr_b = reinterpret_cast<ElementT const*>(b);
  ElementOutput const* ptr_bias = nullptr;
  if constexpr (WithBias) {
    TVM_FFI_ICHECK(bias_ptr != nullptr);
    ptr_bias = reinterpret_cast<ElementOutput const*>(bias_ptr);
  }
  ElementOutput* ptr_d = reinterpret_cast<ElementOutput*>(out);
  ElementComputeEpilogue const* ptr_scales_a = reinterpret_cast<ElementComputeEpilogue const*>(scales_a);
  ElementComputeEpilogue const* ptr_scales_b = reinterpret_cast<ElementComputeEpilogue const*>(scales_b);

  StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  StrideC stride_c;
  StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
  typename Gemm::Arguments args = {
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {const_cast<ElementT*>(ptr_a), stride_a, const_cast<ElementT*>(ptr_b), stride_b},
      {{}, nullptr, stride_c, ptr_d, stride_d}};

  if constexpr (WithBias) {
    args.epilogue.thread = {
        {ptr_scales_a},
        {{ptr_scales_b}, {}, {}},
        {ptr_bias},
        {},
    };
  } else {
    args.epilogue.thread = {
        {ptr_scales_a},
        {{ptr_scales_b}, {}, {}},
        {},
    };
  }
  return args;
}

template <typename Gemm, bool WithBias>
void launch_sm90_fp8_scaled_mm(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int m,
    int n,
    int k) {
  auto args = prepare_sm90_fp8_args<Gemm, WithBias>(out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
  Gemm gemm_op;

  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = alloc_tensor({static_cast<int64_t>(workspace_size)}, dl_uint8, device);
  auto stream = get_stream(device);

  auto can_implement = gemm_op.can_implement(args);
  TVM_FFI_ICHECK(can_implement == cutlass::Status::kSuccess);

  auto status = gemm_op.run(args, workspace.data_ptr(), stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess);
}

template <typename OutType, typename CTAShape, typename ClusterShape, typename MainloopScheduleType, typename TileSchedulerType>
void sm90_fp8_dispatch_bias(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int m,
    int n,
    int k) {
  using ElementInput = cutlass::float_e4m3_t;
  using ElementOutput = OutType;
  using AccumElementType = float;
  using EpilogueScheduleType = cutlass::epilogue::TmaWarpSpecialized;

  if (bias_ptr != nullptr) {
    using Gemm = typename DeviceGemmFp8RowwiseSm90<
        ElementInput,
        ElementOutput,
        AccumElementType,
        CTAShape,
        ClusterShape,
        MainloopScheduleType,
        EpilogueScheduleType,
        TileSchedulerType,
        true>::Gemm;
    return launch_sm90_fp8_scaled_mm<Gemm, true>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
  } else {
    using Gemm = typename DeviceGemmFp8RowwiseSm90<
        ElementInput,
        ElementOutput,
        AccumElementType,
        CTAShape,
        ClusterShape,
        MainloopScheduleType,
        EpilogueScheduleType,
        TileSchedulerType,
        false>::Gemm;
    return launch_sm90_fp8_scaled_mm<Gemm, false>(device, out, a, b, scales_a, scales_b, nullptr, m, n, k);
  }
}

template <typename OutType>
void sm90_fp8_dispatch_shape(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int m,
    int n,
    int k) {
  using FastPingpongScheduler = cutlass::gemm::KernelTmaWarpSpecializedPingpongFP8FastAccum;
  using FastBasicScheduler = cutlass::gemm::KernelTmaWarpSpecializedFP8FastAccum;
  using PersistentTileScheduler = cutlass::gemm::PersistentScheduler;
  using BasicTileScheduler = void;

  if (m <= 1) {
    return sm90_fp8_dispatch_bias<
        OutType, cute::Shape<cute::_64, cute::_64, cute::_128>, cute::Shape<cute::_1, cute::_8, cute::_1>,
        FastBasicScheduler, BasicTileScheduler>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
  }
  if (m <= 64) {
    return sm90_fp8_dispatch_bias<
        OutType, cute::Shape<cute::_64, cute::_64, cute::_128>, cute::Shape<cute::_1, cute::_4, cute::_1>,
        FastPingpongScheduler, PersistentTileScheduler>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
  } else if (m <= 256) {
    return sm90_fp8_dispatch_bias<
        OutType, cute::Shape<cute::_64, cute::_64, cute::_128>, cute::Shape<cute::_1, cute::_1, cute::_1>,
        FastPingpongScheduler, PersistentTileScheduler>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
  } else if (m <= 1024) {
    return sm90_fp8_dispatch_bias<
        OutType, cute::Shape<cute::_128, cute::_128, cute::_128>, cute::Shape<cute::_1, cute::_1, cute::_1>,
        FastPingpongScheduler, PersistentTileScheduler>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
  } else {
    return sm90_fp8_dispatch_bias<
        OutType, cute::Shape<cute::_128, cute::_128, cute::_128>, cute::Shape<cute::_2, cute::_1, cute::_1>,
        FastPingpongScheduler, PersistentTileScheduler>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
  }
}
#endif  // CUDA_VERSION >= 12000

#if FLASHINFER_ENABLE_SM100 && defined CUDA_VERSION && CUDA_VERSION >= 12080
template <
    typename ElementType,
    typename OutElementType,
    typename AccumElementType,
    typename CTAShape,
    typename ClusterShape,
    typename MainloopScheduleType,
    typename EpilogueScheduleType,
    typename TileSchedulerType = void,
    bool WithBias = false>
struct DeviceGemmFp8RowwiseSm100 {
  static_assert(std::is_same_v<ElementType, cutlass::float_e4m3_t>, "ElementType must be FP8(e4m3)");
  using TileShape = CTAShape;
  using Accum = cutlass::epilogue::fusion::Sm90AccFetch;

  using ElementComputeEpilogue = float;
  using ScaleA = cutlass::epilogue::fusion::Sm90ColBroadcast<
      0,
      TileShape,
      ElementComputeEpilogue,
      ElementComputeEpilogue,
      cute::Stride<cute::Int<1>, cute::Int<0>, cute::Int<0>>>;

  using ScaleB = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0,
      TileShape,
      ElementComputeEpilogue,
      ElementComputeEpilogue,
      cute::Stride<cute::Int<0>, cute::Int<1>, cute::Int<0>>>;

  using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0,
      TileShape,
      OutElementType,
      OutElementType,
      cute::Stride<cute::Int<0>, cute::Int<1>, cute::Int<0>>>;

  using Compute0 = cutlass::epilogue::fusion::
      Sm90Compute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute0 = cutlass::epilogue::fusion::Sm90EVT<Compute0, ScaleB, Accum>;

  using LayoutA = cutlass::layout::RowMajor;
  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementType>::value;

  using LayoutB = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementType>::value;

  using ElementC = void;
  using LayoutC = cutlass::layout::RowMajor;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<OutElementType>::value;

  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignmentD = AlignmentC;

  using Compute1MulAdd = cutlass::epilogue::fusion::
      Sm90Compute<cutlass::multiply_add, OutElementType, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Compute1Mul = cutlass::epilogue::fusion::
      Sm90Compute<cutlass::multiplies, OutElementType, float, cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute = typename std::conditional_t<
      WithBias,
      cutlass::epilogue::fusion::Sm90EVT<Compute1MulAdd, ScaleA, EVTCompute0, Bias>,
      cutlass::epilogue::fusion::Sm90EVT<Compute1Mul, ScaleA, EVTCompute0>>;
  using ArgumentType = typename EVTCompute::Arguments;

  using ElementAccumulator = AccumElementType;
  using ElementCompute = float;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100,
      cutlass::arch::OpClassTensorOp,
      TileShape,
      ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementCompute,
      ElementC,
      LayoutC,
      AlignmentC,
      OutElementType,
      LayoutD,
      AlignmentD,
      EpilogueScheduleType,
      EVTCompute>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100,
      cutlass::arch::OpClassTensorOp,
      ElementType,
      LayoutA,
      AlignmentA,
      ElementType,
      LayoutB,
      AlignmentB,
      ElementAccumulator,
      TileShape,
      ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopScheduleType>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static ArgumentType prepare_args(float const* a_scales, float const* b_scales, void const* bias_ptr = nullptr) {
    auto a_args = typename ScaleA::Arguments{const_cast<float*>(a_scales)};
    auto b_args = typename ScaleB::Arguments{const_cast<float*>(b_scales)};

    typename EVTCompute0::Arguments evt0_args{b_args, {}, {}};

    if constexpr (WithBias) {
      TVM_FFI_ICHECK(bias_ptr != nullptr);
      auto bias_args = typename Bias::Arguments{const_cast<OutElementType*>(reinterpret_cast<OutElementType const*>(bias_ptr))};
      return ArgumentType{a_args, evt0_args, bias_args, {}};
    } else {
      (void)bias_ptr;
      return ArgumentType{a_args, evt0_args, {}};
    }
  }
};

template <typename GemmType, bool WithBias>
typename GemmType::Gemm::Arguments prepare_sm100_fp8_args(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int32_t m,
    int32_t n,
    int32_t k) {
  using Gemm = typename GemmType::Gemm;
  using ElementT = typename Gemm::ElementA;
  using ElementOutput = typename Gemm::ElementD;
  using GemmKernel = typename Gemm::GemmKernel;

  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = StrideC;

  ElementT const* ptr_a = reinterpret_cast<ElementT const*>(a);
  ElementT const* ptr_b = reinterpret_cast<ElementT const*>(b);

  StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  StrideC stride_c = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1));
  StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));

  typename GemmKernel::MainloopArguments mainloop_args{
      const_cast<ElementT*>(ptr_a), stride_a, const_cast<ElementT*>(ptr_b), stride_b};

  typename GemmKernel::ProblemShape prob_shape = {m, n, k, 1};

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device.device_id;
  {
    int sm_count = 0;
    cudaError_t status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.device_id);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "cudaDeviceGetAttribute(MultiProcessorCount) failed: " << cudaGetErrorString(status);
    hw_info.sm_count = sm_count;
  }

  typename GemmKernel::TileSchedulerArguments scheduler = {};

  auto ptr_d = static_cast<ElementOutput*>(out);

  auto prepare_epilogue_args = [&]() {
    if constexpr (WithBias) {
      return typename GemmKernel::EpilogueArguments{
          GemmType::prepare_args(scales_a, scales_b, bias_ptr), ptr_d, stride_c, ptr_d, stride_d};
    } else {
      return typename GemmKernel::EpilogueArguments{
          GemmType::prepare_args(scales_a, scales_b), ptr_d, stride_c, ptr_d, stride_d};
    }
  };

  typename GemmKernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      prob_shape,
      mainloop_args,
      prepare_epilogue_args(),
      hw_info,
      scheduler};

  return args;
}

template <typename GemmType, bool WithBias>
void launch_sm100_fp8_scaled_mm(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int32_t m,
    int32_t n,
    int32_t k) {
  auto args = prepare_sm100_fp8_args<GemmType, WithBias>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);

  typename GemmType::Gemm gemm_op;
  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = alloc_tensor({static_cast<int64_t>(workspace_size)}, dl_uint8, device);
  auto stream = get_stream(device);

  auto can_implement = gemm_op.can_implement(args);
  TVM_FFI_ICHECK(can_implement == cutlass::Status::kSuccess);

  auto status = gemm_op.run(args, workspace.data_ptr(), stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess);
}

template <typename OutType>
void sm100_fp8_dispatch_bias(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int32_t m,
    int32_t n,
    int32_t k) {
  using CTAShapeDefault = cute::Shape<cute::_256, cute::_128, cute::_64>;
  using ClusterShapeDefault = cute::Shape<cute::_2, cute::_2, cute::_1>;

  using CTAShape256 = cute::Shape<cute::_128, cute::_128, cute::_128>;
  using ClusterShape256 = cute::Shape<cute::_2, cute::_1, cute::_1>;

  using CTAShape64 = cute::Shape<cute::_64, cute::_64, cute::_128>;
  using ClusterShape64 = cute::Shape<cute::_1, cute::_1, cute::_1>;

  using CTAShape16 = cute::Shape<cute::_64, cute::_64, cute::_128>;
  using ClusterShape16 = cute::Shape<cute::_1, cute::_4, cute::_1>;

  using MainloopScheduleType = cutlass::gemm::collective::KernelScheduleAuto;
  using EpilogueScheduleType = cutlass::epilogue::collective::EpilogueScheduleAuto;
  using TileSchedulerType = void;

  using ElementInput = cutlass::float_e4m3_t;
  using ElementOutput = OutType;
  using AccumElementType = float;

  using BiasGemmDefault = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShapeDefault, ClusterShapeDefault, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, true>;
  using BiasGemm256 = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShape256, ClusterShape256, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, true>;
  using BiasGemm64 = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShape64, ClusterShape64, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, true>;
  using BiasGemm16 = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShape16, ClusterShape16, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, true>;

  using GemmDefault = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShapeDefault, ClusterShapeDefault, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, false>;
  using Gemm256 = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShape256, ClusterShape256, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, false>;
  using Gemm64 = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShape64, ClusterShape64, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, false>;
  using Gemm16 = DeviceGemmFp8RowwiseSm100<
      ElementInput, ElementOutput, AccumElementType, CTAShape16, ClusterShape16, MainloopScheduleType, EpilogueScheduleType, TileSchedulerType, false>;

  uint32_t const mp2 = std::max(static_cast<uint32_t>(16), next_pow_2(static_cast<uint32_t>(m)));

  if (bias_ptr != nullptr) {
    if (mp2 <= 16) {
      return launch_sm100_fp8_scaled_mm<BiasGemm16, true>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
    } else if (mp2 <= 64) {
      return launch_sm100_fp8_scaled_mm<BiasGemm64, true>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
    } else if (mp2 <= 256) {
      return launch_sm100_fp8_scaled_mm<BiasGemm256, true>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
    } else {
      return launch_sm100_fp8_scaled_mm<BiasGemmDefault, true>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
    }
  } else {
    if (mp2 <= 16) {
      return launch_sm100_fp8_scaled_mm<Gemm16, false>(device, out, a, b, scales_a, scales_b, nullptr, m, n, k);
    } else if (mp2 <= 64) {
      return launch_sm100_fp8_scaled_mm<Gemm64, false>(device, out, a, b, scales_a, scales_b, nullptr, m, n, k);
    } else if (mp2 <= 256) {
      return launch_sm100_fp8_scaled_mm<Gemm256, false>(device, out, a, b, scales_a, scales_b, nullptr, m, n, k);
    } else {
      return launch_sm100_fp8_scaled_mm<GemmDefault, false>(device, out, a, b, scales_a, scales_b, nullptr, m, n, k);
    }
  }
}

template <typename OutType>
void sm100_fp8_dispatch_shape(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    float const* scales_a,
    float const* scales_b,
    void const* bias_ptr,
    int32_t m,
    int32_t n,
    int32_t k) {
  return sm100_fp8_dispatch_bias<OutType>(device, out, a, b, scales_a, scales_b, bias_ptr, m, n, k);
}
#endif  // FLASHINFER_ENABLE_SM100 && CUDA_VERSION >= 12080

void fp8_scaled_mm(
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

  CHECK_INPUT_TYPE(mat_a, dl_float8_e4m3fn);
  CHECK_INPUT_TYPE(mat_b, dl_float8_e4m3fn);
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

  TVM_FFI_ICHECK_EQ(scales_a.numel(), mat_a.size(0)) << "size of scales_a is not matched";
  TVM_FFI_ICHECK_EQ(scales_b.numel(), mat_b.size(1)) << "size of scales_b is not matched";

  TVM_FFI_ICHECK_EQ(out.size(0), mat_a.size(0));
  TVM_FFI_ICHECK_EQ(out.size(1), mat_b.size(1));

  // Optional bias: must match output dtype and be contiguous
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

  // Alignment checks (same as sgl)
  TVM_FFI_ICHECK(((k * int(get_element_size(mat_a))) % 16) == 0) << "mat_a must be multiple of 16 bytes";
  TVM_FFI_ICHECK(((k2 * int(get_element_size(mat_b))) % 16) == 0) << "mat_b must be multiple of 16 bytes";
  TVM_FFI_ICHECK(((n * int(get_element_size(out))) % 16) == 0) << "out must be multiple of 16 bytes";

  auto device = mat_a.device();
  int sm_version = get_sm_version();

  // sgl_kernel dispatch order:
  // - SM100 (CUDA>=12.8)
  // - SM90  (CUDA>=12.0)
  // - SM89  (CUDA>=12.4)

#if FLASHINFER_ENABLE_SM100 && defined CUDA_VERSION && CUDA_VERSION >= 12080
  if (sm_version >= 100) {
    if (out.dtype() == dl_bfloat16) {
      sm100_fp8_dispatch_shape<cutlass::bfloat16_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          static_cast<float*>(scales_a.data_ptr()),
          static_cast<float*>(scales_b.data_ptr()),
          bias_ptr,
          m,
          n,
          k);
    } else {
      sm100_fp8_dispatch_shape<cutlass::half_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          static_cast<float*>(scales_a.data_ptr()),
          static_cast<float*>(scales_b.data_ptr()),
          bias_ptr,
          m,
          n,
          k);
    }
    return;
  }
#elif defined CUDA_VERSION && CUDA_VERSION >= 12080
  if (sm_version >= 100) {
    TVM_FFI_LOG_AND_THROW(NotImplementedError)
        << "fp8_scaled_mm: SM100 path disabled (FLASHINFER_ENABLE_SM100=0).";
  }
#endif

#if defined CUDA_VERSION && CUDA_VERSION >= 12000
  if (sm_version >= 90) {
    if (out.dtype() == dl_bfloat16) {
      sm90_fp8_dispatch_shape<cutlass::bfloat16_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          static_cast<float*>(scales_a.data_ptr()),
          static_cast<float*>(scales_b.data_ptr()),
          bias_ptr,
          m,
          n,
          k);
    } else {
      sm90_fp8_dispatch_shape<cutlass::half_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          static_cast<float*>(scales_a.data_ptr()),
          static_cast<float*>(scales_b.data_ptr()),
          bias_ptr,
          m,
          n,
          k);
    }
    return;
  }
#endif

#if defined CUDA_VERSION && CUDA_VERSION >= 12040
  if (sm_version == 89) {
    int64_t lda = mat_a.stride(0);
    int64_t ldb = mat_b.stride(1);
    int64_t ldc = out.stride(0);

    if (out.dtype() == dl_bfloat16) {
      sm89_fp8_dispatch_shape<cutlass::bfloat16_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          static_cast<float*>(scales_a.data_ptr()),
          static_cast<float*>(scales_b.data_ptr()),
          bias_ptr,
          static_cast<uint32_t>(m),
          static_cast<uint32_t>(n),
          static_cast<uint32_t>(k),
          lda,
          ldb,
          ldc);
    } else {
      sm89_fp8_dispatch_shape<cutlass::half_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          static_cast<float*>(scales_a.data_ptr()),
          static_cast<float*>(scales_b.data_ptr()),
          bias_ptr,
          static_cast<uint32_t>(m),
          static_cast<uint32_t>(n),
          static_cast<uint32_t>(k),
          lda,
          ldb,
          ldc);
    }
    return;
  }
#endif

  TVM_FFI_ICHECK(false) << "No implemented fp8_scaled_mm for current compute capability: " << sm_version;
}

