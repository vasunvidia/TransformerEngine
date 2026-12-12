# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused operation for forward NVFP4 GEMM + SwiGLU."""

from __future__ import annotations
import math
import os
from typing import Any, Optional

import torch

import transformer_engine_torch as tex
from ...cpp_extensions import general_gemm
from ...cpu_offload import is_cpu_offload_enabled, mark_activation_offload
from ...tensor import Quantizer
from ...tensor.nvfp4_tensor import NVFP4Quantizer
from ...tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
from ..basic import BasicLinear, SwiGLU
from ..op import FusedOperation, FusibleOperation, OperationContext


_rht_cache: dict[tuple[int, torch.device], torch.Tensor] = {}


def _rht_for(quantizer: NVFP4Quantizer) -> torch.Tensor:
    """Transposed RHT matrix of the quantizer, as the fused kernel reads it."""
    key = (quantizer.rht_matrix_random_sign_mask_t, quantizer.rht_matrix.device)
    rht = _rht_cache.get(key)
    if rht is None:
        rht = quantizer.rht_matrix.t().contiguous()
        _rht_cache[key] = rht
    return rht


def _fused_quantizer(quantizer: Optional[Quantizer]) -> bool:
    """Whether the SwiGLU output quantizer can take the GEMM epilogue's amaxes."""
    return (
        isinstance(quantizer, NVFP4Quantizer)
        and quantizer.with_rht
        and quantizer.with_post_rht_amax
        and not quantizer.row_scaled_nvfp4
    )


class _GemmSwiGLU:
    """``general_gemm`` replacement that also computes SwiGLU and its amaxes.

    It runs the fused kernel only for an unadorned NVFP4 GEMM with BF16
    output; any other call goes to ``general_gemm``. After a fused call,
    ``swiglu`` and ``amax`` hold the SwiGLU output and its
    ``[rowwise amax, post-RHT columnwise amax]``.

    """

    def __init__(self, rht_matrix: torch.Tensor) -> None:
        self.rht_matrix = rht_matrix
        self.swiglu: Optional[torch.Tensor] = None
        self.amax: Optional[torch.Tensor] = None

    def __call__(
        self,
        weight: Any,
        input_: Any,
        *,
        out_dtype: Optional[torch.dtype] = None,
        quantization_params: Optional[Quantizer] = None,
        alpha: float = 1.0,
        beta: Optional[float] = None,
        accumulate: bool = False,
        out: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple:
        if (
            isinstance(weight, NVFP4TensorStorage)
            and isinstance(input_, NVFP4TensorStorage)
            and out_dtype == torch.bfloat16
            and quantization_params is None
            and alpha == 1.0
            and beta is None
            and not accumulate
            and out is None
            and bias is None
            and weight._rowwise_data is not None
            and input_._rowwise_data is not None
            and input_._with_gemm_swizzled_scales
            and not weight._row_scaled_nvfp4
            and not input_._row_scaled_nvfp4
        ):
            if not weight._with_gemm_swizzled_scales:
                tex.swizzle_scales_for_gemm_(weight)
            n = weight.size(0)
            in_shape = input_.size()
            m = math.prod(in_shape[:-1])
            device = input_._rowwise_data.device
            gate_up = torch.empty(m, n, dtype=torch.bfloat16, device=device)
            swiglu = torch.empty(m, n // 2, dtype=torch.bfloat16, device=device)
            amax = torch.empty(2, dtype=torch.float32, device=device)
            if tex.nvfp4_gemm_swiglu_rht_amax(
                weight, input_, self.rht_matrix, gate_up, swiglu, amax
            ):
                self.swiglu = swiglu.view(*in_shape[:-1], n // 2)
                self.amax = amax
                return gate_up.view(*in_shape[:-1], n), None, None, None
        return general_gemm(
            weight,
            input_,
            out_dtype=out_dtype,
            quantization_params=quantization_params,
            alpha=alpha,
            beta=beta,
            accumulate=accumulate,
            out=out,
            bias=bias,
            **kwargs,
        )


class ForwardLinearSwiGLU(FusedOperation):
    """Fused forward NVFP4 GEMM + SwiGLU

    The GEMM epilogue writes both the GEMM output and its SwiGLU, and
    computes the amaxes the next NVFP4 quantization needs (the
    rowwise amax and the amax after the random Hadamard transform),
    so SwiGLU's output is quantized without a separate amax pass.
    Enabled with ``NVTE_FUSED_NVFP4_LINEAR_SWIGLU=1``; it requires a
    TE build with ``NVTE_WITH_CUTEDSL=1`` and
    ``NVTE_ENABLE_CUTEDSL_BACKEND=1`` at run time, and falls back to
    the unfused computation whenever the kernel does not support the
    call.

    """

    def __init__(self, *, linear: BasicLinear, swiglu: SwiGLU) -> None:
        super().__init__((linear, swiglu))

    def fuser_forward(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,
        *,
        basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],
        prev_op_grad_output_quantizer: Optional[Quantizer],
        next_op_input_quantizer: Optional[Quantizer],
        basic_op_kwargs: list[dict[str, Any]],
        use_custom_ops: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[()]]]:
        del basic_op_extra_inputs, use_custom_ops  # no extra inputs; never a custom op
        linear, swiglu = self.basic_ops
        linear_ctx, swiglu_ctx = basic_op_ctxs
        if basic_op_kwargs[1]:
            raise ValueError("SwiGLU forward does not expect keyword arguments")

        # GEMM, with the SwiGLU epilogue when the kernel supports the call
        args = linear.pack_forward_args(
            [linear_ctx],
            input_,
            prev_op_grad_output_quantizer=prev_op_grad_output_quantizer,
            next_op_input_quantizer=swiglu.get_input_quantizer(),
            basic_op_kwargs=basic_op_kwargs[:1],
        )
        gemm = None
        if args.with_quantized_compute and _fused_quantizer(next_op_input_quantizer):
            gemm = _GemmSwiGLU(_rht_for(next_op_input_quantizer))
        gate_up, _, aux = BasicLinear.forward_compute(args, gemm=gemm)
        linear.forward_setup_context([linear_ctx], args, aux)

        # SwiGLU
        swiglu_prev_quantizer = linear.get_grad_output_quantizer()
        if gemm is None or gemm.swiglu is None:
            out = swiglu.op_forward(
                swiglu_ctx,
                gate_up,
                prev_op_grad_output_quantizer=swiglu_prev_quantizer,
                next_op_input_quantizer=next_op_input_quantizer,
            )
            return out, [(), ()]
        out = tex.nvfp4_quantize_with_amax(
            gemm.swiglu, next_op_input_quantizer, gemm.amax[0:1], gemm.amax[1:2]
        )
        if swiglu_ctx.requires_grad:
            if is_cpu_offload_enabled():
                mark_activation_offload(gate_up)
            swiglu_ctx.save_for_backward(gate_up)
            swiglu_ctx.dtype = torch.bfloat16
            swiglu_ctx.prev_op_grad_output_quantizer = swiglu_prev_quantizer
        return out, [(), ()]

    @staticmethod
    def fuse_forward_ops(
        ops: list[FusibleOperation],
        *,
        recipe=None,
        **unused,  # pylint: disable=unused-argument
    ) -> list[FusibleOperation]:
        """Apply operation fusion for forward pass.

        Parameters
        ----------
        ops : list of FusibleOperation
            Forward pass operations.
        recipe : Recipe, optional
            Quantization recipe.

        Returns
        -------
        ops : list of FusibleOperation
            Updated forward pass operations

        """
        if os.getenv("NVTE_FUSED_NVFP4_LINEAR_SWIGLU", "0") != "1":
            return ops
        if recipe is None or not recipe.nvfp4():
            return ops

        out = []
        window = []
        for op in ops:
            window.append(op)
            if len(window) < 2:
                continue
            linear, swiglu = window
            if (
                isinstance(linear, BasicLinear)
                and type(swiglu) is SwiGLU  # pylint: disable=unidiomatic-typecheck
                and linear.tensor_parallel_mode != "row"
                and swiglu.glu_interleave_size is None
                and not swiglu.cache_quantized_input
            ):
                out.append(ForwardLinearSwiGLU(linear=linear, swiglu=swiglu))
                window = []
            else:
                out.append(window.pop(0))
        out.extend(window)
        return out
