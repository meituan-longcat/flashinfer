// Ported from sgl_kernel/csrc/gemm/fp8_blockwise_gemm_kernel.cu
// (JIT-only integration for FlashInfer)

#include <cuda_runtime.h>

// SM100 path (copied from sgl_kernel, uses CUTLASS 3.x blockwise scale config)
#include <cutlass/arch/arch.h>
#include <cutlass/arch/memory.h>
#include <cutlass/arch/mma.h>
#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/thread/mma.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/matrix_coord.h>
#include <cutlass/numeric_types.h>
#include <cutlass/tensor_ref.h>
#include <cutlass/util/host_tensor.h>
#include <cutlass/util/tensor_view_io.h>

#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/default_epilogue.hpp>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

#include "sgl_cutlass_extensions/gemm/fp8_blockwise_gemm_sm90_dispatch.cuh"

// Avoid including "tvm_ffi_utils.h" in this TU because it introduces a global
// `Tensor` alias (tvm::ffi::Tensor), which can make CUTLASS/CUTE's unqualified
// `Tensor` ambiguous in SM90 threadblock fusion visitors during template instantiation.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include "dlpack/dlpack.h"

using namespace cute;

#ifndef FLASHINFER_ENABLE_SM100
// Default off: avoid instantiating SM100 CUTLASS epilogue in this TU.
// SM100 instantiation is also unnecessary when building only sm_90a.
// Enable only when you intentionally build and run SM100 kernels.
#define FLASHINFER_ENABLE_SM100 0
#endif

using tvm::ffi::TensorView;
using tvm::ffi::Optional;
namespace ffi = tvm::ffi;

inline constexpr int64_t encode_dlpack_dtype(DLDataType dtype) {
  return (dtype.code << 16) | (dtype.bits << 8) | dtype.lanes;
}

constexpr DLDataType dl_float16 = DLDataType{kDLFloat, 16, 1};
constexpr DLDataType dl_float32 = DLDataType{kDLFloat, 32, 1};
constexpr DLDataType dl_uint8 = DLDataType{kDLUInt, 8, 1};
constexpr DLDataType dl_bfloat16 = DLDataType{kDLBfloat, 16, 1};
constexpr DLDataType dl_float8_e4m3fn = DLDataType{kDLFloat8_e4m3fn, 8, 1};

#define CHECK_CUDA(x) \
  TVM_FFI_ICHECK_EQ((x).device().device_type, kDLCUDA) << #x " must be a CUDA tensor";
#define CHECK_CONTIGUOUS(x) TVM_FFI_ICHECK((x).IsContiguous()) << #x " must be contiguous";
#define CHECK_LAST_DIM_CONTIGUOUS(x) \
  TVM_FFI_ICHECK_EQ((x).stride(-1), 1) << #x " must be contiguous at last dimension";
#define CHECK_DIM(d, x) TVM_FFI_ICHECK_EQ((x).ndim(), (d)) << #x " must be a " #d "D tensor";
#define CHECK_DEVICE(a, b)                                           \
  TVM_FFI_ICHECK_EQ((a).device().device_type, (b).device().device_type); \
  TVM_FFI_ICHECK_EQ((a).device().device_id, (b).device().device_id);
#define CHECK_INPUT_TYPE(x, st) \
  TVM_FFI_ICHECK_EQ((x).dtype(), (st)) << "Inconsistency of Tensor type: " #x;

inline int64_t get_element_size(TensorView x) { return (x.dtype().bits * x.dtype().lanes) / 8; }

inline cudaStream_t get_stream(DLDevice device) {
  return static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
}

inline ffi::Tensor alloc_tensor(tvm::ffi::Shape shape, DLDataType dtype, DLDevice device) {
  return ffi::Tensor::FromEnvAlloc(TVMFFIEnvTensorAlloc, shape, dtype, device);
}

inline bool is_contiguous_vector(TensorView t) {
  if (!t.IsContiguous()) return false;
  if (t.ndim() == 1) return true;
  if (t.ndim() == 2) {
    int64_t s0 = t.size(0);
    int64_t s1 = t.size(1);
    return (s0 == 1) || (s1 == 1);
  }
  return false;
}

inline int round_up(int x, int m) { return ((x + m - 1) / m) * m; }

__global__ void pack_scales_b_row_major_f32(
    float* __restrict__ dst,           // [rows, cols] row-major
    const float* __restrict__ src,     // [rows, cols] with arbitrary stride
    int64_t src_s0,
    int64_t src_s1,
    int rows,
    int cols) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * cols;
  if (idx >= total) return;
  int i = idx / cols;
  int j = idx - i * cols;
  dst[i * cols + j] = src[i * src_s0 + j * src_s1];
}

__global__ void pack_scales_a_kmajor_padded_f32(
    float* __restrict__ dst_kmajor,    // physical row-major [kblocks, mpadded]
    const float* __restrict__ src,     // logical [m, kblocks] with arbitrary stride
    int64_t src_s0,
    int64_t src_s1,
    int m,
    int mpadded,
    int kblocks) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = kblocks * mpadded;
  if (idx >= total) return;
  int kb = idx / mpadded;
  int r = idx - kb * mpadded;
  float v = 0.0f;
  if (r < m) {
    v = src[r * src_s0 + kb * src_s1];
  }
  dst_kmajor[kb * mpadded + r] = v;
}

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

#if FLASHINFER_ENABLE_SM100 && defined CUDA_VERSION && CUDA_VERSION >= 12080
template <
    typename OutType,
    typename MmaTileShape,
    typename PerSmTileShape,
    typename EpilogueTileShape,
    typename ScalesPerTile,
    int TileSizeM_ = 128,
    class ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>>
void launch_sm100_fp8_blockwise_scaled_mm(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    void const* scales_a,
    void const* scales_b,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
  static constexpr int ScaleMsPerTile = size<0>(ScalesPerTile{});
  static constexpr int ScaleGranularityM = size<0>(MmaTileShape{}) / ScaleMsPerTile;
  static constexpr int ScaleGranularityN = size<1>(MmaTileShape{}) / size<1>(ScalesPerTile{});
  static constexpr int ScaleGranularityK = size<2>(MmaTileShape{}) / size<2>(ScalesPerTile{});

  using ElementAB = cutlass::float_e4m3_t;
  using ElementA = ElementAB;
  using ElementB = ElementAB;
  using ElementC = void;
  using ElementD = OutType;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;
  using LayoutC = LayoutD;

  using ScaleConfig = cutlass::detail::Sm100BlockwiseScaleConfig<
      ScaleGranularityM,
      ScaleGranularityN,
      ScaleGranularityK,
      cute::UMMA::Major::MN,
      cute::UMMA::Major::K>;
  using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
  using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  static constexpr int AlignmentC = AlignmentD;

  using ElementAccumulator = float;
  using ElementCompute = float;
  using ArchTag = cutlass::arch::Sm100;
  using OperatorClass = cutlass::arch::OpClassTensorOp;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag,
          cutlass::arch::OpClassTensorOp,
          PerSmTileShape,
          ClusterShape,
          EpilogueTileShape,
          ElementAccumulator,
          ElementCompute,
          ElementC,
          LayoutC,
          AlignmentC,
          ElementD,
          LayoutD,
          AlignmentD,
          cutlass::epilogue::TmaWarpSpecialized1Sm>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          ElementA,
          cute::tuple<LayoutA, LayoutSFA>,
          AlignmentA,
          ElementB,
          cute::tuple<LayoutB, LayoutSFB>,
          AlignmentB,
          ElementAccumulator,
          MmaTileShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          cutlass::gemm::KernelTmaWarpSpecializedBlockwise1SmSm100>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  Gemm gemm_op;

  auto a_ptr = static_cast<ElementAB const*>(a);
  auto b_ptr = static_cast<ElementAB const*>(b);
  auto scales_a_ptr = static_cast<float const*>(scales_a);
  auto scales_b_ptr = static_cast<float const*>(scales_b);
  auto c_ptr = static_cast<ElementD*>(out);

  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideD = typename GemmKernel::StrideD;
  using StrideC = typename GemmKernel::StrideD;

  StrideA a_stride = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  StrideB b_stride = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  StrideC c_stride = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1));
  LayoutSFA layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(make_shape(m, n, k, 1));
  LayoutSFB layout_SFB = ScaleConfig::tile_atom_to_shape_SFB(make_shape(m, n, k, 1));

  typename GemmKernel::MainloopArguments mainloop_args{
      const_cast<ElementAB*>(a_ptr),
      a_stride,
      const_cast<ElementAB*>(b_ptr),
      b_stride,
      const_cast<float*>(scales_a_ptr),
      layout_SFA,
      const_cast<float*>(scales_b_ptr),
      layout_SFB};

  typename GemmKernel::EpilogueArguments epilogue_args{{}, c_ptr, c_stride, c_ptr, c_stride};
  epilogue_args.thread.alpha = 1.0f;

  typename GemmKernel::Arguments args = {
      cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1}, mainloop_args, epilogue_args};

  auto can_implement = gemm_op.can_implement(args);
  TVM_FFI_ICHECK(can_implement == cutlass::Status::kSuccess) << cutlassGetStatusString(can_implement);

  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = alloc_tensor({static_cast<int64_t>(workspace_size)}, dl_uint8, device);

  auto init_status = gemm_op.initialize(args, workspace.data_ptr());
  TVM_FFI_ICHECK(init_status == cutlass::Status::kSuccess) << cutlassGetStatusString(init_status);

  auto status = gemm_op.run(stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess) << cutlassGetStatusString(status);
}

template <typename OutType>
void sm100_fp8_blockwise_dispatch_shape(
    DLDevice device,
    void* out,
    void const* a,
    void const* b,
    void const* scales_a,
    void const* scales_b,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
  if (m <= 128) {
    using MmaTileShape = cute::Shape<cute::_64, cute::_128, cute::_128>;
    using PerSmTileShape = cute::Shape<cute::_64, cute::_128, cute::_128>;
    using EpilogueTileShape = cute::Shape<cute::_64, cute::_64>;
    using ScalesPerTile = cute::Shape<cute::_64, cute::_1, cute::_1>;
    launch_sm100_fp8_blockwise_scaled_mm<OutType, MmaTileShape, PerSmTileShape, EpilogueTileShape, ScalesPerTile>(
        device, out, a, b, scales_a, scales_b, m, n, k, stream);
  } else {
    using MmaTileShape = cute::Shape<cute::_128, cute::_128, cute::_128>;
    using PerSmTileShape = cute::Shape<cute::_128, cute::_128, cute::_128>;
    using EpilogueTileShape = cute::Shape<cute::_128, cute::_64>;
    using ScalesPerTile = cute::Shape<cute::_128, cute::_1, cute::_1>;
    launch_sm100_fp8_blockwise_scaled_mm<OutType, MmaTileShape, PerSmTileShape, EpilogueTileShape, ScalesPerTile>(
        device, out, a, b, scales_a, scales_b, m, n, k, stream);
  }
}
#endif  // FLASHINFER_ENABLE_SM100 && CUDA_VERSION >= 12080

void fp8_blockwise_scaled_mm(
    TensorView out,
    TensorView mat_a,
    TensorView mat_b,
    TensorView scales_a,
    TensorView scales_b) {
  CHECK_DIM(2, mat_a);
  CHECK_DIM(2, mat_b);
  CHECK_DIM(2, scales_a);
  CHECK_DIM(2, scales_b);
  CHECK_DIM(2, out);

  CHECK_CUDA(mat_a);
  CHECK_CUDA(mat_b);
  CHECK_CUDA(scales_a);
  CHECK_CUDA(scales_b);
  CHECK_CUDA(out);

  CHECK_DEVICE(mat_a, mat_b);
  CHECK_DEVICE(mat_a, scales_a);
  CHECK_DEVICE(mat_a, scales_b);
  CHECK_DEVICE(mat_a, out);

  CHECK_LAST_DIM_CONTIGUOUS(mat_a);
  CHECK_CONTIGUOUS(out);

  // Layout expectations (same as sgl_kernel)
  TVM_FFI_ICHECK_EQ(mat_b.stride(0), 1) << "mat_b must be column major (stride(0) == 1)";

  CHECK_INPUT_TYPE(mat_a, dl_float8_e4m3fn);
  CHECK_INPUT_TYPE(mat_b, dl_float8_e4m3fn);
  CHECK_INPUT_TYPE(scales_a, dl_float32);
  CHECK_INPUT_TYPE(scales_b, dl_float32);

  TVM_FFI_ICHECK(out.dtype() == dl_float16 || out.dtype() == dl_bfloat16)
      << "out must be float16 or bfloat16";

  int m = static_cast<int>(mat_a.size(0));
  int k = static_cast<int>(mat_a.size(1));
  int k2 = static_cast<int>(mat_b.size(0));
  int n = static_cast<int>(mat_b.size(1));
  TVM_FFI_ICHECK_EQ(k, k2) << "mat_a and mat_b shapes cannot be multiplied";

  // Match sgl_kernel checks.
  TVM_FFI_ICHECK_EQ(scales_a.size(0), mat_a.size(0)) << "size of scales_a is not matched";
  TVM_FFI_ICHECK_EQ(scales_a.size(1), mat_a.size(1) / 128) << "size of scales_a is not matched";
  TVM_FFI_ICHECK_EQ(scales_b.size(0), mat_b.size(0) / 128) << "size of scales_b is not matched";
  TVM_FFI_ICHECK_EQ(scales_b.size(1), mat_b.size(1) / 128) << "size of scales_b is not matched";
  // We pack scales_a/scales_b internally, so we don't require a specific stride pattern here.

  TVM_FFI_ICHECK_EQ(out.size(0), mat_a.size(0));
  TVM_FFI_ICHECK_EQ(out.size(1), mat_b.size(1));

  // Alignment checks (same as sgl_kernel)
  TVM_FFI_ICHECK(((k * int(get_element_size(mat_a))) % 16) == 0) << "mat_a must be multiple of 16 bytes";
  TVM_FFI_ICHECK(((k2 * int(get_element_size(mat_b))) % 16) == 0) << "mat_b must be multiple of 16 bytes";
  TVM_FFI_ICHECK(((n * int(get_element_size(out))) % 16) == 0) << "out must be multiple of 16 bytes";

  auto device = mat_a.device();
  cudaStream_t stream = get_stream(device);

  int sm_version = get_sm_version();

#if defined(CUTLASS_ARCH_MMA_SM90_SUPPORTED)
#if defined CUDA_VERSION && CUDA_VERSION >= 12000
  if (sm_version == 90) {
    // IMPORTANT (FlashInfer TVM-FFI environment):
    // TVMFFIEnvTensorAlloc may not support allocating FP8 tensors (DLDataType code 10).
    // We can still allocate a byte buffer (uint8) because FP8(e4m3fn) is 1 byte / element.
    // This enables in-kernel padding without triggering "Unsupported code 10".
    int original_rows = m;
    int mpadded = round_up(m, 4);
    int kblocks = k / 128;
    int nblocks = n / 128;

    // Prepare A pointer (pad to mpadded if needed).
    void* a_ptr = mat_a.data_ptr();
    ffi::Tensor a_padded_u8;
    if (mpadded != original_rows) {
      a_padded_u8 = alloc_tensor({mpadded, k}, dl_uint8, device);
      a_ptr = a_padded_u8.data_ptr();
      // mat_a is FP8 (1 byte/elt), row-major contiguous at last dim.
      size_t row_bytes = static_cast<size_t>(k);
      cudaMemcpyAsync(a_ptr, mat_a.data_ptr(), row_bytes * static_cast<size_t>(original_rows),
                      cudaMemcpyDeviceToDevice, stream);
      cudaMemsetAsync(static_cast<char*>(a_ptr) + row_bytes * static_cast<size_t>(original_rows),
                      0,
                      row_bytes * static_cast<size_t>(mpadded - original_rows),
                      stream);
    }

    // scales_a packed as physical row-major [kblocks, mpadded]
    // (equivalent to a (mpadded, kblocks) column-major view).
    ffi::Tensor scales_a_packed = alloc_tensor({kblocks, mpadded}, dl_float32, device);
    {
      const float* src = static_cast<const float*>(scales_a.data_ptr());
      float* dst = static_cast<float*>(scales_a_packed.data_ptr());
      int threads = 256;
      int total = kblocks * mpadded;
      int blocks = (total + threads - 1) / threads;
      pack_scales_a_kmajor_padded_f32<<<blocks, threads, 0, stream>>>(
          dst, src, scales_a.stride(0), scales_a.stride(1), m, mpadded, kblocks);
    }

    // scales_b contiguous row-major [kblocks, nblocks]
    ffi::Tensor scales_b_contig = alloc_tensor({kblocks, nblocks}, dl_float32, device);
    {
      const float* src = static_cast<const float*>(scales_b.data_ptr());
      float* dst = static_cast<float*>(scales_b_contig.data_ptr());
      int threads = 256;
      int total = kblocks * nblocks;
      int blocks = (total + threads - 1) / threads;
      pack_scales_b_row_major_f32<<<blocks, threads, 0, stream>>>(
          dst, src, scales_b.stride(0), scales_b.stride(1), kblocks, nblocks);
    }

    // Prepare output pointer (pad to mpadded if needed, then slice back).
    void* out_ptr = out.data_ptr();
    ffi::Tensor out_padded;
    if (mpadded != original_rows) {
      out_padded = alloc_tensor({mpadded, n}, out.dtype(), device);
      out_ptr = out_padded.data_ptr();
    }

    if (out.dtype() == dl_bfloat16) {
      cutlass_gemm_blockwise_sm90_fp8_dispatch<cutlass::bfloat16_t>(
          device,
          out_ptr,
          a_ptr,
          mat_b.data_ptr(),
          scales_a_packed.data_ptr(),
          scales_b_contig.data_ptr(),
          mpadded,
          n,
          k);
    } else {
      cutlass_gemm_blockwise_sm90_fp8_dispatch<cutlass::half_t>(
          device,
          out_ptr,
          a_ptr,
          mat_b.data_ptr(),
          scales_a_packed.data_ptr(),
          scales_b_contig.data_ptr(),
          mpadded,
          n,
          k);
    }

    // Slice back if we padded output internally.
    if (mpadded != original_rows) {
      size_t elt = static_cast<size_t>(get_element_size(out));
      cudaMemcpyAsync(out.data_ptr(),
                      out_ptr,
                      static_cast<size_t>(original_rows) * static_cast<size_t>(n) * elt,
                      cudaMemcpyDeviceToDevice,
                      stream);
    }
    return;
  }
#endif
#endif

#if FLASHINFER_ENABLE_SM100 && (defined(CUTLASS_ARCH_MMA_SM100A_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)) && \
    defined CUDA_VERSION && CUDA_VERSION >= 12080
  if (sm_version == 100) {
    if (out.dtype() == dl_bfloat16) {
      sm100_fp8_blockwise_dispatch_shape<cutlass::bfloat16_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          scales_a.data_ptr(),
          scales_b.data_ptr(),
          m,
          n,
          k,
          stream);
    } else {
      sm100_fp8_blockwise_dispatch_shape<cutlass::half_t>(
          device,
          out.data_ptr(),
          mat_a.data_ptr(),
          mat_b.data_ptr(),
          scales_a.data_ptr(),
          scales_b.data_ptr(),
          m,
          n,
          k,
          stream);
    }
    return;
  }
#elif defined CUDA_VERSION && CUDA_VERSION >= 12080
  if (sm_version == 100) {
    TVM_FFI_LOG_AND_THROW(NotImplementedError)
        << "fp8_blockwise_scaled_mm: SM100 path disabled (FLASHINFER_ENABLE_SM100=0).";
  }
#endif

  TVM_FFI_ICHECK(false) << "No implemented fp8_blockwise_scaled_mm for current compute capability: " << sm_version;
}

