/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

// Dispatch of the CuTeDSL RHT + NVFP4 cast (CuTeDSL/cast/nvfp4/rht_cast_nvfp4.py) through TVM-FFI.

#ifndef TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_RHT_CAST_NVFP4_CUTEDSL_CUH_
#define TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_RHT_CAST_NVFP4_CUTEDSL_CUH_

#include <tvm/ffi/any.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <optional>
#include <string>

#include "../common.h"
#include "../tvm_ffi_bridge.h"
#include "../util/cuda_runtime.h"

namespace transformer_engine {
namespace cutedsl_backend {

using namespace tvm_ffi_bridge;

struct RhtCastNvfp4Config {
  static constexpr const char *kEntrypointName = "get_rht_cast_nvfp4_function";
  // M and N must be multiples of the kernel's tile (TILE in the Python module).
  static constexpr size_t kTile = 128;
  // The kernel packs tile indices into 16 bits.
  static constexpr size_t kMaxTiles = 1 << 16;
  static constexpr size_t kRhtDim = 16;

  bool stochastic_rounding;
  bool swizzled_scales;
  // Philox rounds of stochastic rounding, as in the CUTLASS kernel
  uint32_t philox_rounds = NVTE_BUILD_NUM_PHILOX_ROUNDS;
  uint32_t sm_arch = static_cast<uint32_t>(cuda::sm_arch());

  // Bit layout: flags [1:0], SM architecture [10:2], Philox rounds [18:11].
  uint32_t to_id() const {
    NVTE_CHECK(sm_arch < 512, "SM architecture no longer fits in the 9 bits to_id() gives it.");
    NVTE_CHECK(philox_rounds < 256,
               "Philox rounds no longer fit in the 8 bits to_id() gives them.");
    return static_cast<uint32_t>(stochastic_rounding) |
           (static_cast<uint32_t>(swizzled_scales) << 1) | (sm_arch << 2) | (philox_rounds << 11);
  }

  std::string to_key() const {
    return std::string("cutedsl_rht_cast_nvfp4_sm") + std::to_string(sm_arch) +
           (stochastic_rounding ? "_sr" : "_rn") + (swizzled_scales ? "_swizzled" : "_compact") +
           "_philox" + std::to_string(philox_rounds);
  }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    auto entrypoint = tvm::ffi::Function::GetGlobal(kEntrypointName);
    if (!entrypoint.has_value()) {
      return false;
    }
    tvm::ffi::Any result = (*entrypoint)(tvm::ffi::String(fn_name), stochastic_rounding,
                                         swizzled_scales, static_cast<int64_t>(philox_rounds));
    return result.try_cast<bool>().value_or(false);
  }

  std::optional<tvm::ffi::Function> get_kernel() const {
    static TVMFFIConfigCache &cache = TVMFFIConfigCache::create();
    return cache.get_or_load(*this);
  }
};

/*! \brief Run the RHT + NVFP4 cast with the CuTeDSL kernel.
 *
 *  Returns false, without launching anything, when the backend is disabled or the configuration
 *  is not one the kernel handles; the caller then runs the CUTLASS kernel.
 */
inline bool rht_cast_nvfp4_cutedsl(const Tensor &input, Tensor &output,
                                   const Tensor &hadamard_matrix,
                                   const QuantizationConfig &quant_config, const void *rng_state,
                                   cudaStream_t stream) {
  if (!TVMFFICentral::getInstance().get_cutedsl_backend_enabled()) {
    return false;
  }
  if (output.data.dptr == nullptr || output.columnwise_data.dptr == nullptr) {
    report_cutedsl_not_chosen("RHT cast needs both rowwise and columnwise output.");
    return false;
  }
  if (output.scale_inv.dtype != DType::kFloat8E4M3 ||
      output.columnwise_scale_inv.dtype != DType::kFloat8E4M3 ||
      output.get_nvfp4_scale_max() != 448) {
    report_cutedsl_not_chosen("RHT cast needs E4M3 scales with the default global scale bound.");
    return false;
  }
  if (output.row_scaled_nvfp4 || quant_config.nvfp4_4over6_mode != kNVTENVFP44Over6Disabled ||
      quant_config.nvfp4_2d_quantization || quant_config.use_fast_math) {
    report_cutedsl_not_chosen(
        "RHT cast does not handle row-scaled, 4over6, 2D or fast-math quantization.");
    return false;
  }
  auto is_scalar_fp32 = [](const SimpleTensor &t) {
    return t.dptr != nullptr && t.dtype == DType::kFloat32 && t.numel() == 1;
  };
  if (!is_scalar_fp32(output.amax) || !is_scalar_fp32(output.columnwise_amax)) {
    report_cutedsl_not_chosen("RHT cast needs a per-tensor rowwise and columnwise amax.");
    return false;
  }
  if (quant_config.stochastic_rounding && rng_state == nullptr) {
    report_cutedsl_not_chosen("RHT cast with stochastic rounding needs an RNG state.");
    return false;
  }
  if (hadamard_matrix.data.dptr == nullptr || hadamard_matrix.dtype() != DType::kBFloat16) {
    report_cutedsl_not_chosen("RHT cast needs a BF16 Hadamard matrix.");
    return false;
  }
  const size_t m = input.flat_first_dim();
  const size_t n = input.flat_last_dim();
  constexpr size_t tile = RhtCastNvfp4Config::kTile;
  if (m == 0 || m % tile != 0 || n % tile != 0 || m / tile >= RhtCastNvfp4Config::kMaxTiles ||
      n / tile >= RhtCastNvfp4Config::kMaxTiles) {
    report_cutedsl_not_chosen("RHT cast input [", m, ", ", n, "] is not a multiple of ", tile,
                              " or has too many tiles.");
    return false;
  }

  const RhtCastNvfp4Config config{quant_config.stochastic_rounding,
                                  output.with_gemm_swizzled_scales};
  std::optional<tvm::ffi::Function> fn = config.get_kernel();
  if (!fn.has_value()) {
    return false;
  }

  const int32_t device_index = cuda::current_device();
  SimpleTensor x = input.data;
  x.shape = {m, n};
  DLTensorWrapper mX(x, true, device_index);
  DLTensorWrapper mRht(hadamard_matrix.data, true, device_index);
  DLTensorWrapper mAmaxRow(output.amax, false, device_index);
  DLTensorWrapper mAmaxCol(output.columnwise_amax, false, device_index);
  auto address = [](const void *ptr) { return reinterpret_cast<int64_t>(ptr); };
  (*fn)(&mX, &mRht, &mAmaxRow, &mAmaxCol, address(output.columnwise_data.dptr),
        address(output.columnwise_scale_inv.dptr), address(output.data.dptr),
        address(output.scale_inv.dptr), address(rng_state), static_cast<void *>(stream));
  return true;
}

}  // namespace cutedsl_backend
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_RHT_CAST_NVFP4_CUTEDSL_CUH_
