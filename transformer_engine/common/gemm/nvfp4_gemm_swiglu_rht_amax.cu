/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

// Dispatch of the CuTeDSL NVFP4 GEMM + SwiGLU + RHT-amax kernel
// (CuTeDSL/gemm/nvfp4_gemm_swiglu_rht_amax.py) through TVM-FFI.

#include <transformer_engine/gemm.h>

#include <cstdint>
#include <optional>
#include <string>

#include "../common.h"
#include "../util/logging.h"

#ifdef NVTE_WITH_CUTEDSL
#include <tvm/ffi/any.h>
#include <tvm/ffi/function.h>

#include "../tvm_ffi_bridge.h"
#include "../util/cuda_runtime.h"
#endif

namespace transformer_engine {
namespace cutedsl_backend {

#ifdef NVTE_WITH_CUTEDSL

using namespace tvm_ffi_bridge;

struct Nvfp4GemmSwigluRhtAmaxConfig {
  static constexpr const char *kEntrypointName = "get_nvfp4_gemm_swiglu_rht_amax_function";
  // Alignments the kernel is compiled for (see M_ALIGN / K_ALIGN in the Python module).
  static constexpr size_t kMAlign = 128;
  static constexpr size_t kKAlign = 256;
  static constexpr size_t kRhtDim = 16;

  uint32_t ffn;  // N / 2, a compile-time constant of the kernel
  uint32_t sm_arch = static_cast<uint32_t>(cuda::sm_arch());

  // Bit layout: ffn [21:0], SM architecture [30:22].
  uint32_t to_id() const {
    NVTE_CHECK(ffn < (1u << 22), "N / 2 no longer fits in the 22 bits to_id() gives it.");
    NVTE_CHECK(sm_arch < 512, "SM architecture no longer fits in the 9 bits to_id() gives it.");
    return ffn | (sm_arch << 22);
  }

  std::string to_key() const {
    return std::string("cutedsl_nvfp4_gemm_swiglu_rht_amax_sm") + std::to_string(sm_arch) +
           "_ffn" + std::to_string(ffn);
  }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    auto entrypoint = tvm::ffi::Function::GetGlobal(kEntrypointName);
    if (!entrypoint.has_value()) {
      return false;
    }
    tvm::ffi::Any result = (*entrypoint)(tvm::ffi::String(fn_name), static_cast<int64_t>(ffn));
    return result.try_cast<bool>().value_or(false);
  }

  std::optional<tvm::ffi::Function> get_kernel() const {
    static TVMFFIConfigCache &cache = TVMFFIConfigCache::create();
    return cache.get_or_load(*this);
  }
};

namespace {

// Rowwise NVFP4 operand as the kernel reads it: data, GEMM-swizzled scales and amax.
bool nvfp4_rowwise_operand_ok(const Tensor &t, const char *name) {
  if (t.scaling_mode != NVTE_NVFP4_1D_SCALING) {
    report_cutedsl_not_chosen(name, " is not an NVFP4 tensor.");
    return false;
  }
  if (t.data.dptr == nullptr || t.data.dtype != DType::kFloat4E2M1) {
    report_cutedsl_not_chosen(name, " has no rowwise NVFP4 data.");
    return false;
  }
  if (t.scale_inv.dptr == nullptr || !t.with_gemm_swizzled_scales) {
    report_cutedsl_not_chosen(name, " has no GEMM-swizzled rowwise scales.");
    return false;
  }
  if (t.amax.dptr == nullptr || t.amax.dtype != DType::kFloat32 || t.amax.numel() != 1) {
    report_cutedsl_not_chosen(name, " has no rowwise amax.");
    return false;
  }
  return true;
}

bool bf16_matrix_ok(const Tensor &t, size_t rows, size_t cols, const char *name) {
  if (t.data.dptr == nullptr || t.data.dtype != DType::kBFloat16 || t.flat_first_dim() != rows ||
      t.flat_last_dim() != cols) {
    report_cutedsl_not_chosen(name, " is not a BF16 [", rows, ", ", cols, "] tensor.");
    return false;
  }
  return true;
}

}  // namespace

bool nvfp4_gemm_swiglu_rht_amax_cutedsl(const Tensor &weight, const Tensor &input,
                                        const Tensor &rht_matrix, Tensor *gate_up,
                                        Tensor *swiglu, Tensor *amax, cudaStream_t stream) {
  if (!TVMFFICentral::getInstance().get_cutedsl_backend_enabled()) {
    return false;
  }
  if (!nvfp4_rowwise_operand_ok(weight, "weight") || !nvfp4_rowwise_operand_ok(input, "input")) {
    return false;
  }
  const size_t n = weight.flat_first_dim();
  const size_t k = weight.flat_last_dim();
  const size_t m = input.flat_first_dim();
  if (input.flat_last_dim() != k || n % 2 != 0) {
    report_cutedsl_not_chosen("input [", m, ", ", input.flat_last_dim(), "] and weight [", n, ", ",
                              k, "] do not form an FC1 GEMM with an even N.");
    return false;
  }
  if (m % Nvfp4GemmSwigluRhtAmaxConfig::kMAlign != 0 ||
      k % Nvfp4GemmSwigluRhtAmaxConfig::kKAlign != 0) {
    report_cutedsl_not_chosen("M = ", m, " or K = ", k, " is not a multiple of ",
                              Nvfp4GemmSwigluRhtAmaxConfig::kMAlign, " / ",
                              Nvfp4GemmSwigluRhtAmaxConfig::kKAlign, ".");
    return false;
  }
  constexpr size_t rht_dim = Nvfp4GemmSwigluRhtAmaxConfig::kRhtDim;
  if (!bf16_matrix_ok(rht_matrix, rht_dim, rht_dim, "rht_matrix") ||
      !bf16_matrix_ok(*gate_up, m, n, "gate_up") || !bf16_matrix_ok(*swiglu, m, n / 2, "swiglu")) {
    return false;
  }
  if (amax->data.dptr == nullptr || amax->data.dtype != DType::kFloat32 ||
      amax->data.numel() != 2) {
    report_cutedsl_not_chosen("amax is not an FP32 tensor of 2 elements.");
    return false;
  }

  const Nvfp4GemmSwigluRhtAmaxConfig config{/*ffn=*/static_cast<uint32_t>(n / 2)};
  std::optional<tvm::ffi::Function> fn = config.get_kernel();
  if (!fn.has_value()) {
    return false;
  }
  checkCuDriverContext(stream);

  // The kernel max-reduces into amax.
  NVTE_CHECK_CUDA(cudaMemsetAsync(amax->data.dptr, 0, 2 * sizeof(float), stream));

  const int32_t device_index = cuda::current_device();
  DLTensorWrapper mX(input.data, true, device_index);
  DLTensorWrapper mW(weight.data, true, device_index);
  DLTensorWrapper mSX(input.scale_inv, true, device_index);
  DLTensorWrapper mSW(weight.scale_inv, true, device_index);
  DLTensorWrapper mGU(gate_up->data, true, device_index);
  DLTensorWrapper mSwiglu(swiglu->data, true, device_index);
  DLTensorWrapper mRht(rht_matrix.data, true, device_index);
  DLTensorWrapper mAmax(amax->data, false, device_index);
  DLTensorWrapper mXAmax(input.amax, false, device_index);
  DLTensorWrapper mWAmax(weight.amax, false, device_index);
  (*fn)(&mX, &mW, &mSX, &mSW, &mGU, &mSwiglu, &mRht, &mAmax, &mXAmax, &mWAmax,
        static_cast<void *>(stream));
  return true;
}

#endif  // NVTE_WITH_CUTEDSL

}  // namespace cutedsl_backend
}  // namespace transformer_engine

int nvte_nvfp4_gemm_swiglu_rht_amax(const NVTETensor weight, const NVTETensor input,
                                    const NVTETensor rht_matrix, NVTETensor gate_up,
                                    NVTETensor swiglu, NVTETensor amax, cudaStream_t stream) {
  NVTE_API_CALL(nvte_nvfp4_gemm_swiglu_rht_amax);
#ifdef NVTE_WITH_CUTEDSL
  using namespace transformer_engine;
  return cutedsl_backend::nvfp4_gemm_swiglu_rht_amax_cutedsl(
             *convertNVTETensorCheck(weight), *convertNVTETensorCheck(input),
             *convertNVTETensorCheck(rht_matrix), convertNVTETensorCheck(gate_up),
             convertNVTETensorCheck(swiglu), convertNVTETensorCheck(amax), stream)
             ? 1
             : 0;
#else
  (void)weight;
  (void)input;
  (void)rht_matrix;
  (void)gate_up;
  (void)swiglu;
  (void)amax;
  (void)stream;
  return 0;
#endif
}
