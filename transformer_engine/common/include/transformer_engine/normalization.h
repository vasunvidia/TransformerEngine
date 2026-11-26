/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file normalization.h
 *  \brief LayerNorm and RMSNorm functions.
 */

#ifndef TRANSFORMER_ENGINE_NORMALIZATION_H_
#define TRANSFORMER_ENGINE_NORMALIZATION_H_

#include <cuda_runtime_api.h>
#include <stdbool.h>

#include "transformer_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Compute LayerNorm on the input.
 *
 * The formula used:
 * @f[
 * y = \frac{x - E[x]}{\sqrt{Var[x] + \varepsilon}} \gamma + \beta
 * @f]
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 *  N is the product of the input dimensions preceding H. Inputs and outputs
 *  retain their logical shape; normalization is over the last dimension.
 *
 *  \param[in]     x                   Input tensor of shape [..., H].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[in]     beta                Beta tensor of shape [H].
 *  \param[in]     epsilon             Value added to denominator for numerical stability.
 *  \param[in,out] z                   Output tensor of shape [..., H].
 *  \param[out]    mu                  Mean of the input calculated over the last dimension.
 *                                     Shape: [N].
 *  \param[out]    rsigma              Inverse of the variance of the input calculated over
 *                                     the last dimension. Shape: [N].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs in the device.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_layernorm_fwd(const NVTETensor x, const NVTETensor gamma, const NVTETensor beta,
                        const float epsilon, NVTETensor z, NVTETensor mu, NVTETensor rsigma,
                        NVTETensor workspace, const int multiprocessorCount,
                        const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Compute backward of LayerNorm.
 *
 * This function computes the gradient of function:
 * @f[
 * y = \frac{x - E[x]}{\sqrt{Var[x] + \varepsilon}}\gamma + \beta
 * @f]
 * else
 * with respect to \f$x\f$, \f$\gamma\f$ and \f$\beta\f$.
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     dz                  Incoming gradient tensor of shape [..., H].
 *  \param[in]     x                   Forward input tensor of shape [..., H].
 *  \param[in]     mu                  Mean of the input calculated over the last dimension.
 *                                     Shape: [N].
 *  \param[in]     rsigma              Inverse of the variance of the input calculated over
 *                                     the last dimension. Shape: [N].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[out]    dx                  Output gradient of shape [..., H].
 *  \param[out]    dgamma              Gradient for gamma tensor of shape [H].
 *  \param[out]    dbeta               Gradient for beta tensor of shape [H].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs in the device.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_layernorm_bwd(const NVTETensor dz, const NVTETensor x, const NVTETensor mu,
                        const NVTETensor rsigma, const NVTETensor gamma, NVTETensor dx,
                        NVTETensor dgamma, NVTETensor dbeta, NVTETensor workspace,
                        const int multiprocessorCount, const bool zero_centered_gamma,
                        cudaStream_t stream);

/*! \brief Compute RMSNorm.
 *
 * The formula used:
 * @f[
 * y = \frac{x}{RMS_\varepsilon(x)}\gamma
 * @f]
 * where
 * @f[
 * RMS_\varepsilon(x) = \sqrt{\frac{1}{n}\sum_{i=0}^{n-1} x_i^2 + \varepsilon}
 * @f]
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 *  N is the product of the input dimensions preceding H. Inputs and outputs
 *  retain their logical shape; normalization is over the last dimension.
 *
 *  \param[in]     x                   Input tensor of shape [..., H].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[in]     epsilon             Value added to denominator for numerical stability.
 *  \param[in,out] z                   Output tensor of shape [..., H].
 *  \param[out]    rsigma              Reciprocal of the root mean square of the input
 *                                     calculated over the last dimension. Shape: [N].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs in the device.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_fwd(const NVTETensor x, const NVTETensor gamma, const float epsilon, NVTETensor z,
                      NVTETensor rsigma, NVTETensor workspace, const int multiprocessorCount,
                      const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Compute backward of RMSNorm.
 *
 * This function computes the gradient of function:
 * @f[
 * y = \frac{x}{RMS_\varepsilon(x)}\gamma
 * @f]
 * where
 * @f[
 * RMS_\varepsilon(x) = \sqrt{\frac{1}{n}\sum_{i=0}^{n-1} x_i^2 + \varepsilon}
 * @f]
 * with respect to \f$x\f$ and \f$gamma\f$.
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 * With NVTE_RMSNORM_BWD_SINGLE_SWEEP=1 (or nvte_enable_rmsnorm_bwd_single_sweep), supported
 * configurations (see nvte_rmsnorm_bwd_uses_single_sweep) run a single kernel that computes
 * dx and dgamma in one pass over dz and x, ignoring multiprocessorCount; its results agree
 * with the default backward to within BF16 rounding and are deterministic.
 *
 *  \param[in]     dz                  Incoming gradient tensor of shape [..., H].
 *  \param[in]     x                   Forward input tensor of shape [..., H].
 *  \param[in]     rsigma              Reciprocal of the root mean square of the input
 *                                     calculated over the last dimension. Shape: [N].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[out]    dx                  Output gradient of shape [..., H].
 *  \param[out]    dgamma              Gradient for gamma tensor of shape [H].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs in the device.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_bwd(const NVTETensor dz, const NVTETensor x, const NVTETensor rsigma,
                      const NVTETensor gamma, NVTETensor dx, NVTETensor dgamma,
                      NVTETensor workspace, const int multiprocessorCount,
                      const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Compute backward of RMSNorm and add additional tensor to output gradient
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 * With NVTE_RMSNORM_BWD_SINGLE_SWEEP=1 (or nvte_enable_rmsnorm_bwd_single_sweep), supported
 * configurations (those of nvte_rmsnorm_bwd plus a BF16, 16-byte aligned `add` shaped like x)
 * run the single-sweep kernel, which adds `add` to the BF16-rounded dx (one fp32 sum, rounded
 * once): bitwise the single-sweep nvte_rmsnorm_bwd followed by a separate BF16 addition. The
 * regular kernels add in fp32 before rounding dx.
 *
 *  \param[in]     dz                  Incoming gradient tensor of shape [..., H].
 *  \param[in]     x                   Forward input tensor of shape [..., H].
 *  \param[in]     add                 Additional tensor to add to output gradient [..., H].
 *  \param[in]     rsigma              Reciprocal of the root mean square of the input
 *                                     calculated over the last dimension. Shape: [N].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[out]    dx                  Output gradient of shape [..., H].
 *  \param[out]    dgamma              Gradient for gamma tensor of shape [H].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs in the device.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_bwd_add(const NVTETensor dz, const NVTETensor x, const NVTETensor add,
                          const NVTETensor rsigma, const NVTETensor gamma, NVTETensor dx,
                          NVTETensor dgamma, NVTETensor workspace, const int multiprocessorCount,
                          const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Compute a residual add, RMSNorm and the NVFP4 random Hadamard transform amaxes of
 *  the RMSNorm output in one pass.
 *
 * The formulas used:
 * @f[
 * s = x + residual, \quad z = \frac{s}{RMS_\varepsilon(s)}\gamma
 * @f]
 * with @f$ s @f$ rounded to BF16 before the normalization. amax[0] is @f$ \max|z| @f$ and
 * amax[1] is the maximum absolute value of the BF16 16-point random Hadamard transform of
 * @f$ z^T @f$ along the rows, i.e. the rowwise and columnwise amaxes that an NVFP4 quantizer with
 * RHT and post-RHT amax computes for z. Every output is bitwise equal to the one of the separate
 * BF16 add, nvte_rmsnorm_fwd and nvte_hadamard_transform_amax calls, so z can be cast with the
 * precomputed amaxes.
 *
 * Supports BF16 tensors with H = 4096 and N a multiple of 16 on devices of compute capability
 * 10.0 or newer.
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values. The
 * workspace must be zero-filled before its first use; the operation leaves it zero-filled, so it
 * can be reused by later calls on the same stream without a memset.
 *
 *  \param[in]     x                   Input tensor of shape [N, H], or an empty tensor to normalize
 *                                     residual without an add (sum is then not written).
 *  \param[in]     residual            Residual tensor of shape [N, H].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[in]     epsilon             Value added to denominator for numerical stability.
 *  \param[out]    sum                 Sum x + residual of shape [N, H].
 *  \param[out]    z                   RMSNorm output of shape [N, H].
 *  \param[out]    rsigma              Reciprocal of the root mean square of s. Shape: [N].
 *  \param[out]    amax                FP32 tensor with the 2 amaxes (rowwise, columnwise RHT).
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs the operation may use.
 *  \param[in]     random_sign_mask_t  16-bit sign mask of the columnwise random Hadamard
 *                                     transform.
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_fwd_add_rht_amax(const NVTETensor x, const NVTETensor residual,
                                   const NVTETensor gamma, const float epsilon, NVTETensor sum,
                                   NVTETensor z, NVTETensor rsigma, NVTETensor amax,
                                   NVTETensor workspace, const int multiprocessorCount,
                                   const int random_sign_mask_t, cudaStream_t stream);

/*! \brief Set whether to enable cuDNN backend for normalization forward.
 *
 *  \param[in]  enable  Whether to enable cuDNN backend.
 */
void nvte_enable_cudnn_norm_fwd(bool enable);

/*! \brief Set whether to enable cuDNN backend for normalization backward.
 *
 *  \param[in]  enable  Whether to enable cuDNN backend.
 */
void nvte_enable_cudnn_norm_bwd(bool enable);

/*! \brief Force the opt-in single-sweep RMSNorm backward on or off.
 *
 *  By default the single-sweep kernel is used when the environment variable
 *  NVTE_RMSNORM_BWD_SINGLE_SWEEP is set to 1 (read at every call). This call overrides the
 *  environment variable for the rest of the process. Either way, configurations the kernel
 *  does not support use the regular backward (see nvte_rmsnorm_bwd).
 *
 *  \param[in]  enable  Whether to use the single-sweep RMSNorm backward.
 */
void nvte_enable_rmsnorm_bwd_single_sweep(bool enable);

/*! \brief Whether nvte_rmsnorm_bwd would use the single-sweep kernel for these tensors.
 *
 *  True when the single-sweep backward is enabled (see nvte_enable_rmsnorm_bwd_single_sweep)
 *  and supports the configuration: BF16 dz, x, gamma, dx and dgamma, FP32 rsigma, a number of
 *  rows divisible by 32, a hidden size divisible by 32 and at most 3072, 16-byte aligned dz, x,
 *  dx and gamma, and a device of compute capability 9.0 or newer.
 */
bool nvte_rmsnorm_bwd_uses_single_sweep(const NVTETensor dz, const NVTETensor x,
                                        const NVTETensor rsigma, const NVTETensor gamma,
                                        const NVTETensor dx, const NVTETensor dgamma,
                                        const bool zero_centered_gamma);

/*! \brief Fused single-sweep RMSNorm backward for a pre-norm residual block.
 *
 *  Always runs the single-sweep kernel (regardless of NVTE_RMSNORM_BWD_SINGLE_SWEEP); check
 *  nvte_rmsnorm_bwd_fused_supported first. Three optional fusions:
 *   - `dz2`: a second incoming gradient of the normalized output (e.g. when it feeds a MoE
 *     router and the experts). dz = dz + dz2 is formed in fp32 and rounded to BF16 once, as a
 *     separate BF16 addition would.
 *   - `add`: a residual gradient added to the BF16-rounded dx (as nvte_rmsnorm_bwd_add with the
 *     single-sweep kernel).
 *   - `dx_quantized`: an MXFP8 tensor (row-wise and column-wise data, E4M3 or E5M2, compact or
 *     GEMM-swizzled scales, rows divisible by 128, compute capability 10.0+) that receives the
 *     final dx quantized exactly as the MXFP8 quantizer would quantize dx.
 *  Results are bitwise those of the single-sweep nvte_rmsnorm_bwd(_add) applied to the BF16
 *  sum dz + dz2, followed by MXFP8 quantization of dx.
 *
 *  Calling this function with workspace set to an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     dz                  Incoming gradient tensor of shape [..., H].
 *  \param[in]     dz2                 Second incoming gradient [..., H], or NULL.
 *  \param[in]     x                   Forward input tensor of shape [..., H].
 *  \param[in]     add                 Residual gradient added to dx [..., H], or NULL.
 *  \param[in]     rsigma              Reciprocal RMS of the input. Shape: [N].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[out]    dx                  Output gradient of shape [..., H].
 *  \param[out]    dgamma              Gradient for gamma tensor of shape [H].
 *  \param[out]    dx_quantized        MXFP8 copy of dx, or NULL.
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$.
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_bwd_fused(const NVTETensor dz, const NVTETensor dz2, const NVTETensor x,
                            const NVTETensor add, const NVTETensor rsigma, const NVTETensor gamma,
                            NVTETensor dx, NVTETensor dgamma, NVTETensor dx_quantized,
                            NVTETensor workspace, const bool zero_centered_gamma,
                            cudaStream_t stream);

/*! \brief Whether nvte_rmsnorm_bwd_fused supports these tensors (NULL for absent optional ones). */
bool nvte_rmsnorm_bwd_fused_supported(const NVTETensor dz, const NVTETensor dz2,
                                      const NVTETensor x, const NVTETensor add,
                                      const NVTETensor rsigma, const NVTETensor gamma,
                                      const NVTETensor dx, const NVTETensor dgamma,
                                      const NVTETensor dx_quantized,
                                      const bool zero_centered_gamma);

/*! \brief Control whether norm computes `gamma += 1.0` for zero-centered gamma
 *  in weight dtype. If set to false, it will compute in compute dtype.
 *
 *  Currently this only applies to the CuDNN backend. If CuDNN is not used,
 *  this setting has no effect.
 *
 *  \param[in]  enable  Whether to enable zero-centered gamma.
 */
void nvte_enable_zero_centered_gamma_in_weight_dtype(bool enable);

#ifdef __cplusplus
/*! \brief Normalization function type */
enum class NVTE_Norm_Type { LayerNorm, RMSNorm };
#endif

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_NORMALIZATION_H_
