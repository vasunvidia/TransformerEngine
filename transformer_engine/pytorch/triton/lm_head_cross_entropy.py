# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""PyTorch wrappers for the language-model-head cross-entropy Triton kernels."""

from typing import Tuple

import torch
import triton

from transformer_engine.common.triton.lm_head_cross_entropy import (
    count_targets_kernel,
    cross_entropy_grad_inplace_kernel,
    scale_inplace_kernel,
)
from transformer_engine.pytorch.triton.cross_entropy import _FWD_BLOCK_SIZE, _FWD_NUM_WARPS

__all__ = ["count_targets", "cross_entropy_grad_inplace", "scale_inplace"]


def _target_strides(target: torch.Tensor, batch_size: int, n_rows: int) -> Tuple[int, int]:
    if target.dtype != torch.int64:
        raise ValueError("target must be int64")
    if target.dim() == 2:
        if target.shape[0] != batch_size or target.numel() != n_rows:
            raise ValueError("target must be [batch_size, T // batch_size]")
        return target.stride(0), target.stride(1)
    if batch_size != 1 or target.numel() != n_rows:
        raise ValueError("a 1D target needs batch_size 1 and T elements")
    return 0, target.stride(0)


def count_targets(target: torch.Tensor, batch_size: int, ignore_idx: int = -100) -> torch.Tensor:
    """Number of targets not equal to ``ignore_idx``, without a host synchronization.

    Returns an fp32 tensor ``[n, max(n, 1), 1 / max(n, 1)]``.
    """
    n_rows = target.numel()
    strides = _target_strides(target, batch_size, n_rows)
    out = torch.empty(3, dtype=torch.float32, device=target.device)
    count_targets_kernel[(1,)](
        target, *strides, batch_size, n_rows, ignore_idx, out, BLOCK=1024, num_warps=4
    )
    return out


def cross_entropy_grad_inplace(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss: torch.Tensor,
    grad_scale: torch.Tensor,
    batch_size: int,
    ignore_idx: int = -100,
    write_grad: bool = True,
    block_size: int = _FWD_BLOCK_SIZE,
    grad_block_size: int = 2048,
    num_warps: int = _FWD_NUM_WARPS,
) -> None:
    """Cross-entropy loss per token, overwriting the logits with their gradient.

    Parameters
    ----------
    logits : torch.Tensor
        [T, V] logits with unit stride in V. Row ``r`` is token ``(s, b) = (r // batch_size,
        r % batch_size)`` of a sequence-first [s, b] layout. With ``write_grad`` they are
        overwritten by the gradient of ``grad_scale * sum(loss)``.
    target : torch.Tensor
        int64 target indices, [batch_size, T // batch_size] (any strides) or [T] when
        ``batch_size`` is 1.
    loss : torch.Tensor
        fp32 output for the per-token loss, shaped like ``target``.
    grad_scale : torch.Tensor
        fp32 tensor whose first element multiplies the gradient (e.g. 1 / number of tokens).
    batch_size : int
        Number of sequences ``b``.
    ignore_idx : int
        Target value of tokens without loss and gradient.
    write_grad : bool
        Whether to write the gradient; without it the logits are left unchanged.
    block_size, grad_block_size, num_warps : int
        Kernel tiling of the statistics and gradient passes. The defaults accumulate the softmax
        statistics in the order of ``parallel_cross_entropy``'s forward, which the bitwise equality
        of the gradients requires. The gradient pass is elementwise, so its tiling only changes the
        speed.
    """
    n_rows, n_cols = logits.shape
    if logits.stride(1) != 1:
        raise ValueError("logits must have unit stride in the vocabulary dimension")
    target_strides = _target_strides(target, batch_size, n_rows)
    loss_strides = (loss.stride(0), loss.stride(1)) if loss.dim() == 2 else (0, loss.stride(0))
    cross_entropy_grad_inplace_kernel[(n_rows,)](
        logits,
        logits.stride(0),
        target,
        *target_strides,
        loss,
        *loss_strides,
        grad_scale,
        batch_size,
        n_cols,
        ignore_idx,
        BLOCK_SIZE=min(block_size, triton.next_power_of_2(n_cols)),
        GRAD_BLOCK=min(grad_block_size, triton.next_power_of_2(n_cols)),
        WRITE_GRAD=write_grad,
        num_warps=num_warps,
    )


def scale_inplace(x: torch.Tensor, scale: torch.Tensor) -> None:
    """Multiplies contiguous ``x`` by the first element of fp32 ``scale``, read on the GPU.

    Does nothing when that element is 1, so a scale known only on the GPU costs no
    host synchronization and, in the common case, no memory traffic.
    """
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    n = x.numel()
    grid = (min(triton.cdiv(n, 4096), 2048),)
    scale_inplace_kernel[grid](x, scale, n, BLOCK=4096, num_warps=4)
