# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Triton kernels for a language-model head trained with cross-entropy.

The forward pass computes the loss of each token and, in the same pass over its logits,
overwrites the logits with their gradient. Rows are tokens of a sequence-first [s, b] layout,
row ``r`` being token ``(r // batch_size, r % batch_size)``.
"""

import triton
import triton.language as tl

from transformer_engine.common.triton.cross_entropy import _cross_entropy_grad


@triton.jit
def count_targets_kernel(
    target_ptr,
    target_stride_b,
    target_stride_s,
    batch_size,
    n_rows,
    ignore_idx,
    out_ptr,
    BLOCK: tl.constexpr,
):
    """Writes [n, max(n, 1), 1 / max(n, 1)] in fp32, n the number of targets not ignored."""
    count = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(0, n_rows, BLOCK):
        rows = (i + tl.arange(0, BLOCK)).to(tl.int64)
        valid = rows < n_rows
        s_idx = rows // batch_size
        b_idx = rows - s_idx * batch_size
        y = tl.load(
            target_ptr + b_idx * target_stride_b + s_idx * target_stride_s,
            mask=valid,
            other=ignore_idx,
        )
        count += (y != ignore_idx).to(tl.int32)
    n = tl.sum(count).to(tl.float32)
    n_clamped = tl.maximum(n, 1.0)
    one = n_clamped * 0.0 + 1.0
    tl.store(out_ptr + 0, n)
    tl.store(out_ptr + 1, n_clamped)
    tl.store(out_ptr + 2, tl.div_rn(one, n_clamped))


@triton.jit
def cross_entropy_grad_inplace_kernel(
    logits_ptr,
    logits_stride,
    target_ptr,
    target_stride_b,
    target_stride_s,
    loss_ptr,
    loss_stride_b,
    loss_stride_s,
    grad_scale_ptr,
    batch_size,
    n_cols,
    ignore_idx,
    BLOCK_SIZE: tl.constexpr,
    GRAD_BLOCK: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
):
    """Per-token loss and, if WRITE_GRAD, the logits overwritten by ``grad_scale * dloss/dlogits``.

    The gradient of a row is ``(softmax(x) - onehot(y)) * grad_scale``, computed in fp32 as
    Transformer Engine's cross_entropy backward computes it, so the two are bitwise equal.
    Rows whose target is ``ignore_idx`` get zero loss and zero gradient.
    """
    row = tl.program_id(0).to(tl.int64)
    s_idx = row // batch_size
    b_idx = row - s_idx * batch_size
    y = tl.load(target_ptr + b_idx * target_stride_b + s_idx * target_stride_s)
    logits_ptr += row * logits_stride
    loss_out = loss_ptr + b_idx * loss_stride_b + s_idx * loss_stride_s
    if y == ignore_idx:
        if WRITE_GRAD:
            for i in range(0, n_cols, GRAD_BLOCK):
                offs = i + tl.arange(0, GRAD_BLOCK)
                zeros = tl.zeros([GRAD_BLOCK], dtype=tl.float32)
                tl.store(
                    logits_ptr + offs,
                    zeros.to(logits_ptr.dtype.element_ty),
                    mask=offs < n_cols,
                )
        tl.store(loss_out, 0.0)
        return

    # Online softmax statistics
    m = float("-inf")
    d = 0.0
    x_y = tl.load(logits_ptr + y).to(tl.float32)
    for i in range(0, n_cols, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        x = tl.load(logits_ptr + offs, mask=offs < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new))
        m = m_new

    # Gradient, written over the logits
    if WRITE_GRAD:
        grad_scale = tl.load(grad_scale_ptr)
        d_rcp = tl.math.div_rn(1.0, d)
        for i in range(0, n_cols, GRAD_BLOCK):
            offs = i + tl.arange(0, GRAD_BLOCK)
            x = tl.load(logits_ptr + offs, mask=offs < n_cols, other=float("-inf")).to(tl.float32)
            grad = _cross_entropy_grad(x, m, d_rcp, 0.0, offs == y, grad_scale, 0.0)
            tl.store(
                logits_ptr + offs,
                grad.to(logits_ptr.dtype.element_ty),
                mask=offs < n_cols,
            )

    tl.store(loss_out, -(x_y - m - tl.log(d)))


@triton.jit
def scale_inplace_kernel(x_ptr, scale_ptr, n, BLOCK: tl.constexpr):
    """Multiplies x by the fp32 scalar at scale_ptr; does nothing when the scalar is 1."""
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale != 1.0:
        pid = tl.program_id(0)
        n_programs = tl.num_programs(0)
        for start in range(pid * BLOCK, n, n_programs * BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(x_ptr + offs, (x * scale).to(x_ptr.dtype.element_ty), mask=mask)
