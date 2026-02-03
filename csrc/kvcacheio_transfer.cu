/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Ported from sgl_kernel/csrc/kvcacheio/transfer.cu (CUDA path).

#include <cstdint>

#include "tvm_ffi_utils.h"

static constexpr int WARP_SIZE = 32;
static constexpr int64_t DEFAULT_PAGE_SIZE = 16;
static constexpr int64_t DEFAULT_HEAD_NUM = 1;

__device__ __forceinline__ void
transfer_item_warp(int32_t lane_id, const void* src_addr, void* dst_addr, int64_t item_size_bytes) {
  const uint64_t* __restrict__ src = static_cast<const uint64_t*>(src_addr);
  uint64_t* __restrict__ dst = static_cast<uint64_t*>(dst_addr);
  const int total_chunks = static_cast<int>(item_size_bytes / static_cast<int64_t>(sizeof(uint64_t)));

#pragma unroll
  for (int j = lane_id; j < total_chunks; j += WARP_SIZE) {
    uint64_t tmp;
    asm volatile("ld.global.nc.b64 %0,[%1];" : "=l"(tmp) : "l"(src + j) : "memory");
    asm volatile("st.global.cg.b64 [%0],%1;" ::"l"(dst + j), "l"(tmp) : "memory");
  }
}

template <typename T>
__device__ __forceinline__ T* get_global_offset_lf(
    T* base,
    const uintptr_t* __restrict__ /*unused*/,
    int64_t layer_id,
    int64_t layer_dim,
    int64_t page_id,
    int64_t item_size_bytes) {
  return base + layer_id * layer_dim + page_id * item_size_bytes;
}

template <typename T>
__device__ __forceinline__ T* get_global_offset_pf(
    T* base,
    const uintptr_t* __restrict__ /*unused*/,
    int64_t layer_id,
    int64_t page_dim,
    int64_t page_id,
    int64_t item_size_bytes) {
  return base + page_id * page_dim + layer_id * item_size_bytes;
}

template <typename T>
__device__ __forceinline__ T* get_global_offset_lf_tbl(
    T* /*unused*/,
    const uintptr_t* __restrict__ layer_base_tbl,
    int64_t layer_id,
    int64_t /*unused*/,
    int64_t page_id,
    int64_t item_size_bytes) {
  return reinterpret_cast<T*>(layer_base_tbl[layer_id]) + page_id * item_size_bytes;
}

template <typename T>
__device__ __forceinline__ T* get_global_offset_per_head_lf(
    T* base,
    const uintptr_t* __restrict__ /*unused*/,
    int64_t layer_id,
    int64_t layer_dim,
    int64_t page_id,
    int64_t item_size_bytes,
    int64_t head_id,
    int64_t head_num,
    int64_t /*unused*/) {
  return base + layer_id * layer_dim + page_id * item_size_bytes + item_size_bytes / head_num * head_id;
}

template <typename T>
__device__ __forceinline__ T* get_global_offset_per_head_lf_tbl(
    T* /*unused*/,
    const uintptr_t* __restrict__ layer_base_tbl,
    int64_t layer_id,
    int64_t /*unused*/,
    int64_t page_id,
    int64_t item_size_bytes,
    int64_t head_id,
    int64_t head_num,
    int64_t /*unused*/) {
  return reinterpret_cast<T*>(layer_base_tbl[layer_id]) + page_id * item_size_bytes +
         item_size_bytes / head_num * head_id;
}

template <typename T>
__device__ __forceinline__ T* get_global_offset_ph(
    T* base,
    const uintptr_t* __restrict__ /*unused*/,
    int64_t layer_id,
    int64_t page_dim,
    int64_t page_id,
    int64_t item_size_bytes,
    int64_t head_id,
    int64_t head_num,
    int64_t page_size) {
  // [page_num, head_num, page_size, layer_num, head_dim]
  return base + page_id / page_size * page_size * page_dim +
         page_dim / head_num * head_id * page_size +
         page_id % page_size * page_dim / head_num +
         layer_id * item_size_bytes / head_num;
}

template <auto SrcOffsetFn, auto DstOffsetFn>
__global__ void transfer_page_head_kernel_impl(
    const void* __restrict__ src_k,
    void* __restrict__ dst_k,
    const void* __restrict__ src_v,
    void* __restrict__ dst_v,
    const int64_t* __restrict__ src_indices,
    const int64_t* __restrict__ dst_indices,
    int64_t start_layer_id,
    int64_t num_layers_to_process,
    int64_t num_items,
    int64_t items_per_warp,
    int64_t item_size_bytes,
    int64_t src_layout_dim,
    int64_t dst_layout_dim,
    const uintptr_t* __restrict__ src_k_layer_tbl,
    const uintptr_t* __restrict__ dst_k_layer_tbl,
    const uintptr_t* __restrict__ src_v_layer_tbl,
    const uintptr_t* __restrict__ dst_v_layer_tbl,
    int64_t page_size,
    int64_t head_num) {
  int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t lane_id = tid % WARP_SIZE;
  int32_t warp_id = tid / WARP_SIZE;
  const int64_t head_size_bytes = item_size_bytes / head_num;

  for (int i = 0; i < items_per_warp; ++i) {
    int64_t item_id = static_cast<int64_t>(warp_id) * items_per_warp + i;
    if (item_id >= num_items) break;
    const int64_t src_page_id = src_indices[item_id];
    const int64_t dst_page_id = dst_indices[item_id];

    for (int64_t layer_id = start_layer_id; layer_id < start_layer_id + num_layers_to_process; ++layer_id) {
      for (int64_t head_id = 0; head_id < head_num; ++head_id) {
        const char* src_k_ptr = SrcOffsetFn(
            static_cast<const char*>(src_k),
            src_k_layer_tbl,
            layer_id,
            src_layout_dim,
            src_page_id,
            item_size_bytes,
            head_id,
            head_num,
            page_size);
        char* dst_k_ptr = DstOffsetFn(
            static_cast<char*>(dst_k),
            dst_k_layer_tbl,
            layer_id,
            dst_layout_dim,
            dst_page_id,
            item_size_bytes,
            head_id,
            head_num,
            page_size);
        transfer_item_warp(lane_id, src_k_ptr, dst_k_ptr, head_size_bytes);

        const char* src_v_ptr = SrcOffsetFn(
            static_cast<const char*>(src_v),
            src_v_layer_tbl,
            layer_id,
            src_layout_dim,
            src_page_id,
            item_size_bytes,
            head_id,
            head_num,
            page_size);
        char* dst_v_ptr = DstOffsetFn(
            static_cast<char*>(dst_v),
            dst_v_layer_tbl,
            layer_id,
            dst_layout_dim,
            dst_page_id,
            item_size_bytes,
            head_id,
            head_num,
            page_size);
        transfer_item_warp(lane_id, src_v_ptr, dst_v_ptr, head_size_bytes);
      }
    }
  }
}

template <auto SrcOffsetFn, auto DstOffsetFn, bool IsMLA>
__global__ void transfer_kernel_impl(
    const void* __restrict__ src_k,
    void* __restrict__ dst_k,
    const void* __restrict__ src_v,
    void* __restrict__ dst_v,
    const int64_t* __restrict__ src_indices,
    const int64_t* __restrict__ dst_indices,
    int64_t start_layer_id,
    int64_t num_layers_to_process,
    int64_t num_items,
    int64_t items_per_warp,
    int64_t item_size_bytes,
    int64_t src_layout_dim,
    int64_t dst_layout_dim,
    const uintptr_t* __restrict__ src_k_layer_tbl,
    const uintptr_t* __restrict__ dst_k_layer_tbl,
    const uintptr_t* __restrict__ src_v_layer_tbl,
    const uintptr_t* __restrict__ dst_v_layer_tbl) {
  int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t lane_id = tid % WARP_SIZE;
  int32_t warp_id = tid / WARP_SIZE;

  for (int i = 0; i < items_per_warp; ++i) {
    int64_t item_id = static_cast<int64_t>(warp_id) * items_per_warp + i;
    if (item_id >= num_items) break;
    const int64_t src_page_id = src_indices[item_id];
    const int64_t dst_page_id = dst_indices[item_id];

    for (int64_t layer_id = start_layer_id; layer_id < start_layer_id + num_layers_to_process; ++layer_id) {
      const char* src_ptr = SrcOffsetFn(
          static_cast<const char*>(src_k), src_k_layer_tbl, layer_id, src_layout_dim, src_page_id, item_size_bytes);
      char* dst_ptr = DstOffsetFn(
          static_cast<char*>(dst_k), dst_k_layer_tbl, layer_id, dst_layout_dim, dst_page_id, item_size_bytes);
      transfer_item_warp(lane_id, src_ptr, dst_ptr, item_size_bytes);

      if constexpr (!IsMLA) {
        const char* src_v_ptr = SrcOffsetFn(
            static_cast<const char*>(src_v), src_v_layer_tbl, layer_id, src_layout_dim, src_page_id, item_size_bytes);
        char* dst_v_ptr = DstOffsetFn(
            static_cast<char*>(dst_v), dst_v_layer_tbl, layer_id, dst_layout_dim, dst_page_id, item_size_bytes);
        transfer_item_warp(lane_id, src_v_ptr, dst_v_ptr, item_size_bytes);
      }
    }
  }
}

template <auto SrcOffsetFn, auto DstOffsetFn, bool IsMLA, bool PageHeadLayout = false>
static void transfer_kv_launcher(
    const void* src_k_ptr,
    void* dst_k_ptr,
    const void* src_v_ptr,
    void* dst_v_ptr,
    const int64_t* src_indices_ptr,
    const int64_t* dst_indices_ptr,
    int64_t start_layer_id,
    int64_t num_layers_to_process,
    int64_t num_items,
    int64_t item_size_bytes,
    int64_t src_layout_dim,
    int64_t dst_layout_dim,
    const uintptr_t* src_k_tbl_ptr,
    const uintptr_t* dst_k_tbl_ptr,
    const uintptr_t* src_v_tbl_ptr,
    const uintptr_t* dst_v_tbl_ptr,
    int64_t block_quota,
    int64_t num_warps_per_block,
    DLDevice device,
    int64_t page_size = DEFAULT_PAGE_SIZE,
    int64_t head_num = DEFAULT_HEAD_NUM) {
  TVM_FFI_ICHECK(num_items >= 0);
  TVM_FFI_ICHECK(item_size_bytes % 8 == 0) << "Item byte size must be divisible by 8";

  auto div_up = [](int64_t x, int64_t y) { return (x + y - 1) / y; };
  const int64_t items_per_warp = div_up(num_items, block_quota * num_warps_per_block);
  const int32_t num_blocks = static_cast<int32_t>(div_up(num_items, items_per_warp * num_warps_per_block));
  dim3 grid_dim(num_blocks, 1, 1);
  const int32_t threads_per_block = static_cast<int32_t>(num_warps_per_block * WARP_SIZE);

  {
    cudaError_t status = cudaSetDevice(device.device_id);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "cudaSetDevice failed: " << cudaGetErrorString(status);
  }
  cudaStream_t stream = get_stream(device);

  if constexpr (PageHeadLayout) {
    transfer_page_head_kernel_impl<SrcOffsetFn, DstOffsetFn><<<grid_dim, threads_per_block, 0, stream>>>(
        src_k_ptr,
        dst_k_ptr,
        src_v_ptr,
        dst_v_ptr,
        src_indices_ptr,
        dst_indices_ptr,
        start_layer_id,
        num_layers_to_process,
        num_items,
        items_per_warp,
        item_size_bytes,
        src_layout_dim,
        dst_layout_dim,
        src_k_tbl_ptr,
        dst_k_tbl_ptr,
        src_v_tbl_ptr,
        dst_v_tbl_ptr,
        page_size,
        head_num);
  } else {
    transfer_kernel_impl<SrcOffsetFn, DstOffsetFn, IsMLA><<<grid_dim, threads_per_block, 0, stream>>>(
        src_k_ptr,
        dst_k_ptr,
        src_v_ptr,
        dst_v_ptr,
        src_indices_ptr,
        dst_indices_ptr,
        start_layer_id,
        num_layers_to_process,
        num_items,
        items_per_warp,
        item_size_bytes,
        src_layout_dim,
        dst_layout_dim,
        src_k_tbl_ptr,
        dst_k_tbl_ptr,
        src_v_tbl_ptr,
        dst_v_tbl_ptr);
  }

  {
    cudaError_t status = cudaGetLastError();
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "transfer_kv kernel launch failed: " << cudaGetErrorString(status);
  }
}

static void check_indices_and_params(
    TensorView src_indices, TensorView dst_indices, int64_t item_size, int64_t block_quota, int64_t num_warps_per_block) {
  CHECK_INPUT(src_indices);
  CHECK_INPUT(dst_indices);
  CHECK_DIM(1, src_indices);
  CHECK_DIM(1, dst_indices);
  TVM_FFI_ICHECK_EQ(src_indices.dtype(), dl_int64) << "src_indices must be int64";
  TVM_FFI_ICHECK_EQ(dst_indices.dtype(), dl_int64) << "dst_indices must be int64";
  TVM_FFI_ICHECK_EQ(src_indices.size(0), dst_indices.size(0)) << "src_indices/dst_indices must have the same length";
  TVM_FFI_ICHECK(item_size > 0) << "item_size must be positive";
  TVM_FFI_ICHECK_EQ(item_size % 8, 0) << "item_size (bytes) must be divisible by 8";
  TVM_FFI_ICHECK(block_quota > 0) << "block_quota must be positive";
  TVM_FFI_ICHECK(num_warps_per_block > 0) << "num_warps_per_block must be positive";
}


static void check_src_allow_cpu(TensorView src, TensorView dst, const char* src_name, const char* dst_name) {
  TVM_FFI_ICHECK(src.IsContiguous()) << src_name << " must be contiguous";
  const int src_dev = src.device().device_type;
  const int dst_dev = dst.device().device_type;
  TVM_FFI_ICHECK(dst_dev == kDLCUDA) << dst_name << " must be a CUDA tensor";
  TVM_FFI_ICHECK(src_dev == kDLCUDA || src_dev == kDLCPU)
      << src_name << " must be a CUDA tensor or a CPU tensor (pin_memory recommended)";
  if (src_dev == kDLCUDA) {
    TVM_FFI_ICHECK_EQ(src.device().device_id, dst.device().device_id)
        << src_name << " and " << dst_name << " must be on the same CUDA device";
  }
  TVM_FFI_ICHECK_EQ(src.dtype(), dst.dtype()) << src_name << ".dtype() must match " << dst_name << ".dtype()";
}

void transfer_kv_per_layer(
    TensorView src_k,
    TensorView dst_k,
    TensorView src_v,
    TensorView dst_v,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t item_size,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(dst_k);
  CHECK_INPUT(dst_v);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);
  // sgl_kernel allows CPU-pinned source buffers; emulate that here.
  check_src_allow_cpu(src_k, dst_k, "src_k", "dst_k");
  check_src_allow_cpu(src_v, dst_v, "src_v", "dst_v");
  // Indices and destinations must be CUDA and on the same device.
  CHECK_DEVICE(dst_v, dst_k);
  CHECK_DEVICE(src_indices, dst_k);
  CHECK_DEVICE(dst_indices, dst_k);

  transfer_kv_launcher<get_global_offset_lf<const char>, get_global_offset_lf<char>, false>(
      src_k.data_ptr(),
      dst_k.data_ptr(),
      src_v.data_ptr(),
      dst_v.data_ptr(),
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      /*start_layer_id=*/0,
      /*num_layers_to_process=*/1,
      /*num_items=*/src_indices.size(0),
      /*item_size_bytes=*/item_size,
      /*src_layout_dim=*/0,
      /*dst_layout_dim=*/0,
      /*src_k_tbl_ptr=*/nullptr,
      /*dst_k_tbl_ptr=*/nullptr,
      /*src_v_tbl_ptr=*/nullptr,
      /*dst_v_tbl_ptr=*/nullptr,
      block_quota,
      num_warps_per_block,
      dst_k.device());
}

void transfer_kv_per_layer_pf_lf(
    TensorView src_k,
    TensorView dst_k,
    TensorView src_v,
    TensorView dst_v,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t layer_id,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(dst_k);
  CHECK_INPUT(dst_v);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);
  check_src_allow_cpu(src_k, dst_k, "src_k", "dst_k");
  check_src_allow_cpu(src_v, dst_v, "src_v", "dst_v");
  CHECK_DEVICE(dst_v, dst_k);
  CHECK_DEVICE(src_indices, dst_k);
  CHECK_DEVICE(dst_indices, dst_k);

  transfer_kv_launcher<get_global_offset_pf<const char>, get_global_offset_lf<char>, false>(
      src_k.data_ptr(),
      dst_k.data_ptr(),
      src_v.data_ptr(),
      dst_v.data_ptr(),
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      layer_id,
      1,
      src_indices.size(0),
      item_size,
      src_layout_dim,
      0,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      block_quota,
      num_warps_per_block,
      dst_k.device());
}

void transfer_kv_per_layer_ph_lf(
    TensorView src_k,
    TensorView dst_k,
    TensorView src_v,
    TensorView dst_v,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t layer_id,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t page_size,
    int64_t head_num,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(dst_k);
  CHECK_INPUT(dst_v);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);
  check_src_allow_cpu(src_k, dst_k, "src_k", "dst_k");
  check_src_allow_cpu(src_v, dst_v, "src_v", "dst_v");
  CHECK_DEVICE(dst_v, dst_k);
  CHECK_DEVICE(src_indices, dst_k);
  CHECK_DEVICE(dst_indices, dst_k);
  TVM_FFI_ICHECK(page_size > 0);
  TVM_FFI_ICHECK(head_num > 0);
  TVM_FFI_ICHECK_EQ(item_size % head_num, 0);

  transfer_kv_launcher<get_global_offset_ph<const char>, get_global_offset_per_head_lf<char>, false, true>(
      src_k.data_ptr(),
      dst_k.data_ptr(),
      src_v.data_ptr(),
      dst_v.data_ptr(),
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      layer_id,
      1,
      src_indices.size(0),
      item_size,
      src_layout_dim,
      0,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      block_quota,
      num_warps_per_block,
      dst_k.device(),
      page_size,
      head_num);
}

void transfer_kv_all_layer(
    TensorView src_k_layers,
    TensorView dst_k_layers,
    TensorView src_v_layers,
    TensorView dst_v_layers,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t item_size,
    int64_t num_layers,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(src_k_layers);
  CHECK_INPUT(dst_k_layers);
  CHECK_INPUT(src_v_layers);
  CHECK_INPUT(dst_v_layers);
  CHECK_DEVICE(dst_k_layers, src_k_layers);
  CHECK_DEVICE(src_v_layers, src_k_layers);
  CHECK_DEVICE(dst_v_layers, src_k_layers);
  CHECK_DEVICE(src_indices, src_k_layers);
  CHECK_DEVICE(dst_indices, src_k_layers);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);

  TVM_FFI_ICHECK_EQ(src_k_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(dst_k_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_v_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(dst_v_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_k_layers.size(0), num_layers) << "src_k_layers.size(0) != num_layers";

  transfer_kv_launcher<get_global_offset_lf_tbl<const char>, get_global_offset_lf_tbl<char>, false>(
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      0,
      num_layers,
      src_indices.size(0),
      item_size,
      0,
      0,
      static_cast<const uintptr_t*>(src_k_layers.data_ptr()),
      static_cast<const uintptr_t*>(dst_k_layers.data_ptr()),
      static_cast<const uintptr_t*>(src_v_layers.data_ptr()),
      static_cast<const uintptr_t*>(dst_v_layers.data_ptr()),
      block_quota,
      num_warps_per_block,
      src_k_layers.device());
}

void transfer_kv_all_layer_lf_pf(
    TensorView src_k_layers,
    TensorView dst_k,
    TensorView src_v_layers,
    TensorView dst_v,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(src_k_layers);
  CHECK_INPUT(src_v_layers);
  CHECK_INPUT(dst_k);
  CHECK_INPUT(dst_v);
  CHECK_DEVICE(dst_k, src_k_layers);
  CHECK_DEVICE(dst_v, src_k_layers);
  CHECK_DEVICE(src_indices, src_k_layers);
  CHECK_DEVICE(dst_indices, src_k_layers);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);

  TVM_FFI_ICHECK_EQ(src_k_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_v_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_k_layers.size(0), num_layers) << "src_k_layers.size(0) != num_layers";

  transfer_kv_launcher<get_global_offset_lf_tbl<const char>, get_global_offset_pf<char>, false>(
      nullptr,
      dst_k.data_ptr(),
      nullptr,
      dst_v.data_ptr(),
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      0,
      num_layers,
      src_indices.size(0),
      item_size,
      0,
      dst_layout_dim,
      static_cast<const uintptr_t*>(src_k_layers.data_ptr()),
      nullptr,
      static_cast<const uintptr_t*>(src_v_layers.data_ptr()),
      nullptr,
      block_quota,
      num_warps_per_block,
      dst_k.device());
}

void transfer_kv_all_layer_lf_ph(
    TensorView src_k_layers,
    TensorView dst_k,
    TensorView src_v_layers,
    TensorView dst_v,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers,
    int64_t page_size,
    int64_t head_num,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(src_k_layers);
  CHECK_INPUT(src_v_layers);
  CHECK_INPUT(dst_k);
  CHECK_INPUT(dst_v);
  CHECK_DEVICE(dst_k, src_k_layers);
  CHECK_DEVICE(dst_v, src_k_layers);
  CHECK_DEVICE(src_indices, src_k_layers);
  CHECK_DEVICE(dst_indices, src_k_layers);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);

  TVM_FFI_ICHECK_EQ(src_k_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_v_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_k_layers.size(0), num_layers) << "src_k_layers.size(0) != num_layers";
  TVM_FFI_ICHECK(page_size > 0);
  TVM_FFI_ICHECK(head_num > 0);
  TVM_FFI_ICHECK_EQ(item_size % head_num, 0);

  transfer_kv_launcher<get_global_offset_per_head_lf_tbl<const char>, get_global_offset_ph<char>, false, true>(
      nullptr,
      dst_k.data_ptr(),
      nullptr,
      dst_v.data_ptr(),
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      0,
      num_layers,
      src_indices.size(0),
      item_size,
      0,
      dst_layout_dim,
      static_cast<const uintptr_t*>(src_k_layers.data_ptr()),
      nullptr,
      static_cast<const uintptr_t*>(src_v_layers.data_ptr()),
      nullptr,
      block_quota,
      num_warps_per_block,
      dst_k.device(),
      page_size,
      head_num);
}

void transfer_kv_per_layer_mla(
    TensorView src,
    TensorView dst,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t item_size,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(dst);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);
  check_src_allow_cpu(src, dst, "src", "dst");
  CHECK_DEVICE(src_indices, dst);
  CHECK_DEVICE(dst_indices, dst);

  transfer_kv_launcher<get_global_offset_lf<const char>, get_global_offset_lf<char>, true>(
      src.data_ptr(),
      dst.data_ptr(),
      nullptr,
      nullptr,
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      0,
      1,
      src_indices.size(0),
      item_size,
      0,
      0,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      block_quota,
      num_warps_per_block,
      dst.device());
}

void transfer_kv_per_layer_mla_pf_lf(
    TensorView src,
    TensorView dst,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t layer_id,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(dst);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);
  check_src_allow_cpu(src, dst, "src", "dst");
  CHECK_DEVICE(src_indices, dst);
  CHECK_DEVICE(dst_indices, dst);

  transfer_kv_launcher<get_global_offset_pf<const char>, get_global_offset_lf<char>, true>(
      src.data_ptr(),
      dst.data_ptr(),
      nullptr,
      nullptr,
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      layer_id,
      1,
      src_indices.size(0),
      item_size,
      src_layout_dim,
      0,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      block_quota,
      num_warps_per_block,
      dst.device());
}

void transfer_kv_all_layer_mla(
    TensorView src_layers,
    TensorView dst_layers,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t item_size,
    int64_t num_layers,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(src_layers);
  CHECK_INPUT(dst_layers);
  CHECK_DEVICE(dst_layers, src_layers);
  CHECK_DEVICE(src_indices, src_layers);
  CHECK_DEVICE(dst_indices, src_layers);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);

  TVM_FFI_ICHECK_EQ(src_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(dst_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_layers.size(0), num_layers) << "src_layers.size(0) != num_layers";

  transfer_kv_launcher<get_global_offset_lf_tbl<const char>, get_global_offset_lf_tbl<char>, true>(
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      0,
      num_layers,
      src_indices.size(0),
      item_size,
      0,
      0,
      static_cast<const uintptr_t*>(src_layers.data_ptr()),
      static_cast<const uintptr_t*>(dst_layers.data_ptr()),
      nullptr,
      nullptr,
      block_quota,
      num_warps_per_block,
      src_layers.device());
}

void transfer_kv_all_layer_mla_lf_pf(
    TensorView src_layers,
    TensorView dst,
    TensorView src_indices,
    TensorView dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers,
    int64_t block_quota,
    int64_t num_warps_per_block) {
  CHECK_INPUT(src_layers);
  CHECK_INPUT(dst);
  CHECK_DEVICE(dst, src_layers);
  CHECK_DEVICE(src_indices, src_layers);
  CHECK_DEVICE(dst_indices, src_layers);
  check_indices_and_params(src_indices, dst_indices, item_size, block_quota, num_warps_per_block);

  TVM_FFI_ICHECK_EQ(src_layers.dtype(), dl_uint64);
  TVM_FFI_ICHECK_EQ(src_layers.size(0), num_layers) << "src_layers.size(0) != num_layers";

  transfer_kv_launcher<get_global_offset_lf_tbl<const char>, get_global_offset_pf<char>, true>(
      nullptr,
      dst.data_ptr(),
      nullptr,
      nullptr,
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      0,
      num_layers,
      src_indices.size(0),
      item_size,
      0,
      dst_layout_dim,
      static_cast<const uintptr_t*>(src_layers.data_ptr()),
      nullptr,
      nullptr,
      nullptr,
      block_quota,
      num_warps_per_block,
      dst.device());
}

