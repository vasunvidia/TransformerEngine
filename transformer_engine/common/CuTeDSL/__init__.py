# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""CuTeDSL kernels for Transformer Engine.

To expose CuTeDSL kernels to C++, they should be registered via `register_cutedsl_backends()`.
They should provide a string function name which can be used to retrieve the corresponding CuTeDSL kernel function via TVM-FFI.
"""

import tvm_ffi

from transformer_engine.common.CuTeDSL.cast.mxfp8.dequantize_mxfp8 import (
    get_mxfp8_dequantization_function,
)
from transformer_engine.common.CuTeDSL.cast.mxfp8.quantize_mxfp8_common import (
    get_mxfp8_quantization_function,
)
from transformer_engine.common.CuTeDSL.cast.mxfp8.requantize_mxfp8 import (
    get_mxfp8_requantization_function,
)


def get_nvfp4_gemm_swiglu_rht_amax_function(fn_name: str, ffn: int) -> bool:
    """Compile and register the NVFP4 GEMM + SwiGLU + RHT amax kernel (see its module).

    Imported on first use: the kernel needs CUTLASS DSL's SM 10.7 GEMM, which not every
    install has, and that must not keep the other backends from registering.
    """
    # pylint: disable=import-outside-toplevel
    try:
        from transformer_engine.common.CuTeDSL.gemm import nvfp4_gemm_swiglu_rht_amax
    except ImportError as e:
        import logging

        logging.getLogger(__name__).warning(
            "CuTeDSL NVFP4 GEMM + SwiGLU + RHT amax is unavailable, using the unfused path: %s", e
        )
        return False
    return nvfp4_gemm_swiglu_rht_amax.get_nvfp4_gemm_swiglu_rht_amax_function(fn_name, ffn)


def get_rht_cast_nvfp4_function(
    fn_name: str, stochastic_rounding: bool, swizzled_scales: bool, philox_rounds: int
) -> bool:
    """Compile and register the RHT + NVFP4 cast kernel (see its module).

    Imported on first use: the kernel needs CUTLASS DSL's SM 10.7 support, which not every
    install has, and that must not keep the other backends from registering.
    """
    # pylint: disable=import-outside-toplevel
    try:
        from transformer_engine.common.CuTeDSL.cast.nvfp4 import rht_cast_nvfp4
    except ImportError as e:
        import logging

        logging.getLogger(__name__).warning(
            "CuTeDSL RHT + NVFP4 cast is unavailable, using the CUTLASS kernel: %s", e
        )
        return False
    return rht_cast_nvfp4.get_rht_cast_nvfp4_function(
        fn_name, stochastic_rounding, swizzled_scales, philox_rounds
    )


def register_cutedsl_backends():
    """Register all available CuTeDSL backends for on-demand compilation via TVM-FFI.
    The C++ dispatcher retrieves them by the names defined here.
    """
    tvm_ffi.register_global_func(
        "get_mxfp8_quantization_function", get_mxfp8_quantization_function, override=True
    )
    tvm_ffi.register_global_func(
        "get_mxfp8_dequantization_function", get_mxfp8_dequantization_function, override=True
    )
    tvm_ffi.register_global_func(
        "get_mxfp8_requantization_function", get_mxfp8_requantization_function, override=True
    )
    tvm_ffi.register_global_func(
        "get_nvfp4_gemm_swiglu_rht_amax_function",
        get_nvfp4_gemm_swiglu_rht_amax_function,
        override=True,
    )
    tvm_ffi.register_global_func(
        "get_rht_cast_nvfp4_function", get_rht_cast_nvfp4_function, override=True
    )
