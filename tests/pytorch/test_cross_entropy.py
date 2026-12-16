# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import copy
import math
import random
import pytest
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import (
    CustomRecipe,
    DelayedScaling,
    Float8CurrentScaling,
    Format,
    MXFP8BlockScaling,
)
from transformer_engine.pytorch import (
    get_cross_entropy_grad_quantizer,
    is_mxfp8_available,
    lm_head_cross_entropy,
    parallel_cross_entropy,
)
from transformer_engine.pytorch.triton.lm_head_fp8_backward import (
    cross_entropy_fp8_grad,
    lm_head_fp8_backward,
)
from transformer_engine.pytorch.module.base import _quantized_grad_output_matches
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
from transformer_engine.pytorch.tensor.hybrid_tensor import HybridQuantizer
from transformer_engine.pytorch.tensor.identity_tensor import IdentityQuantizer
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
import transformer_engine.pytorch.triton.cross_entropy as triton_cross_entropy

from utils import KernelLaunchCounter, dtype_tols, skip_unsupported_backward_override


class TestParallelCrossEntropy:

    def generate_iters(self, iters: int):
        self.iters = iters

    def generate_infra(self, reduce_loss: bool, label_smoothing: float):
        self.test_loss_func = parallel_cross_entropy
        self.ref_loss_func = torch.nn.CrossEntropyLoss(
            label_smoothing=label_smoothing, reduction="mean" if reduce_loss else "none"
        )

    def generate_input(
        self,
        dtype: torch.dtype,
        swap_dim: bool,
        ignore_idx: bool,
        device: torch.device = "cuda",
    ):
        SQ = random.choice([64, 128])
        batch = random.choice([1, 2])
        vocab = random.choice([64000, 128000])
        ignore = random.sample(range(0, SQ - 1), 5)

        # Generate random data
        if swap_dim:
            self.input_test = torch.rand((SQ, batch, vocab), dtype=dtype, device=device)
            self.tar_test = torch.randint(0, vocab, (SQ, batch), device=device)
        else:
            self.input_test = torch.rand((batch, SQ, vocab), dtype=dtype, device=device)
            self.tar_test = torch.randint(0, vocab, (batch, SQ), device=device)

        if ignore_idx:
            for i in ignore:
                # Ignore 5 indices
                if swap_dim:
                    self.tar_test[i][0] = -100
                else:
                    self.tar_test[0][i] = -100

        # Make copy of data for reference implementation
        self.input_ref = torch.reshape(self.input_test.clone().detach(), (batch * SQ, vocab))
        self.tar_ref = torch.reshape(self.tar_test.clone().detach(), (batch * SQ,))

        # Enable autograd
        self.input_test.requires_grad_()
        self.input_ref.requires_grad_()

    def one_iteration_test(
        self,
        dtype: torch.dtype,
        swap_dim: bool,
        label_smoothing: float,
        reduce_loss: bool,
        ignore_idx: bool = False,
    ):

        # Random data
        self.generate_input(dtype, swap_dim, ignore_idx)

        # Forward pass
        test_loss = self.test_loss_func(
            self.input_test, self.tar_test, label_smoothing, reduce_loss, None
        )
        ref_loss = self.ref_loss_func(self.input_ref, self.tar_ref)

        # Compute square to avoid trivial backward pass
        test_loss = torch.square(test_loss)
        ref_loss = torch.square(ref_loss)

        # Backward pass
        if reduce_loss:
            test_loss.backward()
            ref_loss.backward()
        else:
            test_loss.sum().backward()
            ref_loss.sum().backward()

        # Check that loss and grad input match
        tols = dtype_tols(dtype)
        test_loss = test_loss.to(dtype=torch.float64, device="cpu")
        ref_loss = ref_loss.to(dtype=torch.float64, device="cpu")
        ref_loss = ref_loss.reshape(test_loss.size())
        test_grad_input = self.input_test.grad.to(dtype=torch.float64, device="cpu")
        ref_grad_input = self.input_ref.grad.to(dtype=torch.float64, device="cpu")
        ref_grad_input = ref_grad_input.reshape(test_grad_input.size())
        torch.testing.assert_close(test_loss, ref_loss, **tols)
        torch.testing.assert_close(test_grad_input, ref_grad_input, **tols)

        # Reset data
        self.input_test = None
        self.input_ref = None
        self.tar_test = None
        self.tar_ref = None

    def test_float32_input(self):
        self.generate_iters(5)
        self.generate_infra(True, 0)
        for i in range(self.iters):
            self.one_iteration_test(
                dtype=torch.float32, swap_dim=False, label_smoothing=0, reduce_loss=True
            )

    def test_bfloat16_input(self):
        self.generate_iters(5)
        self.generate_infra(True, 0)
        for i in range(self.iters):
            self.one_iteration_test(
                dtype=torch.bfloat16, swap_dim=False, label_smoothing=0, reduce_loss=True
            )

    def test_swapped_input(self):
        self.generate_iters(5)
        self.generate_infra(True, 0)
        for i in range(self.iters):
            self.one_iteration_test(
                dtype=torch.float32, swap_dim=True, label_smoothing=0, reduce_loss=True
            )

    def test_label_smoothing(self):
        self.generate_iters(3)
        self.generate_infra(True, 0.1)
        for i in range(self.iters):
            self.one_iteration_test(
                dtype=torch.float32, swap_dim=False, label_smoothing=0.1, reduce_loss=True
            )

    def test_non_reduced_loss(self):
        self.generate_iters(1)
        self.generate_infra(False, 0)
        for i in range(self.iters):
            self.one_iteration_test(
                dtype=torch.float32, swap_dim=False, label_smoothing=0, reduce_loss=False
            )

    def test_ignore_idx(self):
        self.generate_iters(5)
        self.generate_infra(False, 0)
        for i in range(self.iters):
            self.one_iteration_test(
                dtype=torch.float32,
                swap_dim=random.choice([True, False]),
                label_smoothing=0,
                reduce_loss=False,
                ignore_idx=True,
            )

    def test_ignore_idx_reduced_loss(self):
        """Test ignore_idx with reduce_loss=True"""
        self.generate_iters(5)
        self.generate_infra(True, 0)  # reduce_loss=True
        for i in range(self.iters):
            self.one_iteration_test(
                dtype=torch.float32,
                swap_dim=random.choice([True, False]),
                label_smoothing=0,
                reduce_loss=True,
                ignore_idx=True,
            )


def test_non_contiguous_transposed_input():
    """Regression test: stride(-2) != shape[-1] should not produce wrong results."""
    s, b, v = 4, 2, 8
    torch.manual_seed(42)
    logits = torch.randn(s, b, v, device="cuda")
    target = torch.randint(0, v, (b, s), device="cuda")

    logits_transposed = logits.transpose(0, 1)  # stride(-2) != shape[-1]
    logits_contiguous = logits_transposed.contiguous()

    assert logits_transposed.stride(-1) == 1
    assert logits_transposed.stride(-2) != logits_transposed.shape[-1]

    loss_t = parallel_cross_entropy(logits_transposed, target, 0.0, False, None)
    loss_c = parallel_cross_entropy(logits_contiguous, target, 0.0, False, None)

    assert torch.allclose(
        loss_t, loss_c
    ), f"Non-contiguous transposed input gave wrong results: {loss_t} vs {loss_c}"


def test_bfloat16_unreduced_external_grad():
    """Apply per-token loss scaling before rounding the BF16 input gradient."""
    logits = torch.zeros(2, 2, 3, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    target = torch.tensor([[0, 1], [2, -100]], device="cuda")
    logits_before = logits.detach().clone()
    external_grad = torch.tensor([[0.01, 0.03], [0.1, 0.7]], device="cuda")
    saved_tensors = []

    def pack_hook(tensor):
        saved_tensors.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda tensor: tensor):
        loss = parallel_cross_entropy(logits, target, 0.0, False, None)

    assert [tensor.dtype for tensor in saved_tensors] == [
        torch.bfloat16,
        torch.float32,
        torch.int64,
    ]
    torch.testing.assert_close(logits, logits_before, rtol=0.0, atol=0.0)
    loss.backward(external_grad)

    ref_logits = logits_before.float().requires_grad_()
    ref_loss = torch.nn.functional.cross_entropy(
        ref_logits.reshape(-1, ref_logits.size(-1)), target.reshape(-1), reduction="none"
    ).reshape_as(target)
    ref_loss.backward(external_grad)
    expected_grad = ref_logits.grad.to(torch.bfloat16)

    torch.testing.assert_close(logits.grad, expected_grad, rtol=0.0, atol=0.0)


def test_bfloat16_loss_matches_float32_input():
    """BF16 and exactly equivalent FP32 logits should produce nearly identical losses."""
    torch.manual_seed(42)
    logits = torch.randn(1, 64, 64000, dtype=torch.bfloat16, device="cuda")
    target = torch.randint(0, logits.size(-1), logits.shape[:-1], device="cuda")

    bf16_loss = parallel_cross_entropy(logits, target, 0.0, False, None)
    fp32_loss = parallel_cross_entropy(logits.float(), target, 0.0, False, None)

    # The input values are identical, but dtype-specialized Triton reductions may
    # differ by a small number of FP32 rounding steps.
    fp32_eps = torch.finfo(torch.float32).eps
    torch.testing.assert_close(bf16_loss, fp32_loss, rtol=2 * fp32_eps, atol=2 * fp32_eps)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_parallel_cross_entropy_matches_pytorch(
    dtype,
    reduce_loss,
    label_smoothing,
    overwrite_input,
):
    """Check loss and externally-scaled gradients against PyTorch."""

    torch.manual_seed(1234)
    shape = (2, 5, 37)
    target = torch.randint(0, shape[-1], shape[:-1], device="cuda")
    target[0, 1] = -100
    # Use the same BF16-representable inputs for both dtypes so that the FP32
    # loss comparison measures only the implementation's arithmetic.
    values = torch.randn(shape, dtype=torch.bfloat16, device="cuda").to(dtype)

    logits = values.clone().requires_grad_()
    ref_logits = values.float().clone().requires_grad_()

    loss = parallel_cross_entropy(
        logits,
        target,
        label_smoothing,
        reduce_loss,
        overwrite_input=overwrite_input,
    )
    ref_loss = torch.nn.functional.cross_entropy(
        ref_logits.reshape(-1, shape[-1]),
        target.reshape(-1),
        label_smoothing=label_smoothing,
        reduction="mean" if reduce_loss else "none",
    )
    if reduce_loss:
        ref_loss = ref_loss.reshape_as(loss)
    else:
        ref_loss = ref_loss.reshape_as(target)

    external_grad = (
        torch.full_like(loss, 0.37) if reduce_loss else torch.randn_like(loss, dtype=torch.float32)
    )
    loss.backward(external_grad)
    ref_loss.backward(external_grad)

    assert loss.dtype == ref_loss.dtype == torch.float32
    torch.testing.assert_close(loss, ref_loss, **dtype_tols(torch.float32))
    expected_grad = ref_logits.grad.to(dtype)
    torch.testing.assert_close(logits.grad, expected_grad, **dtype_tols(dtype))


@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_parallel_cross_entropy_saved_state_and_buffer_reuse(reduce_loss, overwrite_input):
    """The saved input buffer is input-typed and becomes the returned derivative."""

    torch.manual_seed(42)
    logits = torch.randn(2, 3, 11, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    target = torch.tensor([[0, -100, 4], [7, 2, 10]], device="cuda")
    before = logits.detach().clone()
    version_before = logits._version
    other_consumer = logits.square().sum()
    saved_tensors = []

    def pack_hook(tensor):
        saved_tensors.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda tensor: tensor):
        loss = parallel_cross_entropy(
            logits,
            target,
            label_smoothing=0.1,
            reduce_loss=reduce_loss,
            overwrite_input=overwrite_input,
        )

    assert len(saved_tensors) == 3 + int(reduce_loss)
    saved_input, stats, saved_target, *optional_tensors = saved_tensors
    assert saved_input.shape == logits.shape
    assert saved_input.dtype == logits.dtype
    assert stats.shape == (target.numel(), 2)
    assert stats.dtype == torch.float32
    assert saved_target.numel() == target.numel()
    assert saved_target.dtype == torch.int64
    if reduce_loss:
        n_non_ignore = optional_tensors[0]
        assert n_non_ignore.shape == (1,)
        assert n_non_ignore.dtype == torch.int64
        assert n_non_ignore.item() == target.numel() - 1
    else:
        assert not optional_tensors

    if overwrite_input:
        assert saved_input.data_ptr() == logits.data_ptr()
    else:
        assert saved_input.data_ptr() != logits.data_ptr()
    torch.testing.assert_close(logits, before, rtol=0.0, atol=0.0)
    assert logits._version == version_before

    expected_max = before.float().amax(dim=-1).reshape(-1)
    expected_denominator = (
        torch.exp(before.float() - expected_max.reshape(logits.shape[0], logits.shape[1], 1))
        .sum(dim=-1)
        .reshape(-1)
    )
    torch.testing.assert_close(stats[:, 0], expected_max, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(stats[:, 1], expected_denominator, rtol=1e-6, atol=1e-6)

    external_grad = torch.randn_like(loss)
    loss.backward(external_grad)
    assert logits._version == version_before + int(overwrite_input)

    # Backward writes directly into the tensor saved by forward.
    torch.testing.assert_close(saved_input, logits.grad, rtol=0.0, atol=0.0)
    if overwrite_input:
        assert not torch.equal(logits, before)
    else:
        torch.testing.assert_close(logits, before, rtol=0.0, atol=0.0)

    if overwrite_input:
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            other_consumer.backward()
    else:
        other_consumer.backward()


@pytest.mark.parametrize("layout", ["transpose", "strided_vocab"])
def test_parallel_cross_entropy_safe_mode_supported_layouts(layout):
    """Safe mode copies non-contiguous logical layouts directly into its work buffer."""

    torch.manual_seed(17)
    if layout == "transpose":
        values = torch.randn(3, 2, 13, device="cuda").transpose(0, 1)
    else:
        values = torch.randn(2, 3, 26, device="cuda")[..., ::2]
    logits = values.detach().requires_grad_()
    reference = values.detach().clone().requires_grad_()
    target = torch.randint(0, values.shape[-1], values.shape[:-1], device="cuda")
    external_grad = torch.randn(values.shape[:-1], device="cuda")

    loss = parallel_cross_entropy(logits, target)
    ref_loss = torch.nn.functional.cross_entropy(
        reference.reshape(-1, reference.shape[-1]),
        target.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    loss.backward(external_grad)
    ref_loss.backward(external_grad)

    torch.testing.assert_close(loss, ref_loss, **dtype_tols(torch.float32))
    torch.testing.assert_close(logits.grad, reference.grad, **dtype_tols(torch.float32))


def test_parallel_cross_entropy_validation_errors():
    """Reject inputs that violate dtype, shape, device, overwrite, or gradient quantizer
    assumptions."""

    target = torch.zeros((2, 3), dtype=torch.int64, device="cuda")
    logits = torch.randn(2, 3, 5, device="cuda")

    with pytest.raises(ValueError, match="3D"):
        parallel_cross_entropy(logits.reshape(6, 5), target)
    with pytest.raises(TypeError, match="BF16 or FP32"):
        parallel_cross_entropy(logits.half(), target)
    with pytest.raises(TypeError, match="int64"):
        parallel_cross_entropy(logits, target.int())
    with pytest.raises(ValueError, match="one target"):
        parallel_cross_entropy(logits, target[:, :2])
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        parallel_cross_entropy(logits, target, label_smoothing=1.1)
    with pytest.raises(ValueError, match="contiguous"):
        parallel_cross_entropy(
            logits.transpose(0, 1),
            target.transpose(0, 1),
            overwrite_input=True,
        )
    with pytest.raises(ValueError, match="cuda"):
        parallel_cross_entropy(logits.cpu(), target.cpu())
    with pytest.raises(TypeError, match="MXFP8Quantizer"):
        parallel_cross_entropy(
            logits,
            target,
            grad_quantizer=Float8CurrentScalingQuantizer(te.DType.kFloat8E4M3, device="cuda"),
        )


def test_parallel_cross_entropy_deprecated_input_alias():
    """The deprecated _input keyword remains compatible with the replaced path."""

    logits = torch.randn(2, 3, 5, device="cuda")
    target = torch.zeros((2, 3), dtype=torch.int64, device="cuda")
    with pytest.warns(FutureWarning, match="_input"):
        alias_loss = parallel_cross_entropy(logits, target, _input=logits)
    direct_loss = parallel_cross_entropy(logits, target)
    torch.testing.assert_close(alias_loss, direct_loss)


def _logits_with_argmax_cases(shape, dtype):
    """BF16-representable logits whose rows exercise ties within and across the blocks of the
    single-rank forward kernel."""

    torch.manual_seed(7)
    values = torch.randn(shape, dtype=torch.bfloat16, device="cuda").to(dtype)
    vocab = shape[-1]
    block = triton_cross_entropy._FWD_BLOCK_SIZE
    peak = 8.0
    values[0, 0, [5, vocab - 30000]] = peak  # equal maxima in different blocks
    values[0, 1, [vocab - 30000, vocab - 4]] = peak  # equal maxima in later blocks
    values[0, 2, [100, 7]] = peak  # equal maxima in the same block
    values[0, 3, vocab - 1] = peak  # a strictly larger maximum in the last block
    values[0, 4] = 0.5  # a constant row
    values[1, 0, [block - 1, block]] = peak  # equal maxima on both sides of a block boundary
    return values


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_parallel_cross_entropy_return_argmax(dtype, reduce_loss, label_smoothing, overwrite_input):
    """The argmax matches torch.argmax, and loss and gradient do not change with it."""

    shape = (2, 5, 70000)
    values = _logits_with_argmax_cases(shape, dtype)
    target = torch.randint(0, shape[-1], shape[:-1], device="cuda")
    target[1, 1] = -100
    expected_argmax = torch.argmax(values, dim=-1)

    logits = values.clone().requires_grad_()
    loss = parallel_cross_entropy(
        logits, target, label_smoothing, reduce_loss, overwrite_input=overwrite_input
    )
    argmax_logits = values.clone().requires_grad_()
    argmax_loss, argmax = parallel_cross_entropy(
        argmax_logits,
        target,
        label_smoothing,
        reduce_loss,
        overwrite_input=overwrite_input,
        return_argmax=True,
    )

    assert argmax.dtype == torch.int64
    assert not argmax.requires_grad
    torch.testing.assert_close(argmax, expected_argmax, rtol=0, atol=0)

    external_grad = torch.randn_like(loss)
    loss.backward(external_grad)
    argmax_loss.backward(external_grad)
    torch.testing.assert_close(argmax_loss, loss, rtol=0, atol=0)
    torch.testing.assert_close(argmax_logits.grad, logits.grad, rtol=0, atol=0)


def test_parallel_cross_entropy_return_argmax_transposed_input():
    """Each argmax belongs to the row of the loss next to it."""

    values = _logits_with_argmax_cases((2, 5, 70000), torch.float32).transpose(0, 1)
    target = torch.randint(0, values.shape[-1], values.shape[:-1], device="cuda")
    loss, argmax = parallel_cross_entropy(values, target, return_argmax=True)
    assert argmax.shape == loss.shape == values.shape[:-1]
    torch.testing.assert_close(argmax, torch.argmax(values, dim=-1), rtol=0, atol=0)


def test_parallel_cross_entropy_return_argmax_nan():
    """As with torch.argmax, a NaN logit counts as the maximum and the first NaN wins, within a
    block and across blocks."""

    nan = float("nan")
    small = torch.tensor(
        [
            [8.0, -10.0, nan, -10.0],
            [nan, 1.0, 5.0, 2.0],
            [1.0, 5.0, 2.0, nan],
            [3.0, nan, 3.0, nan],
            [nan, nan, nan, nan],
            [float("inf"), 1.0, nan, 2.0],
        ],
        device="cuda",
    )
    large = torch.randn(4, 70000, device="cuda")
    pair = torch.tensor([nan, 50.0], device="cuda")
    large[0, [40000, 10]] = pair  # NaN in a later block than the maximum
    large[1, [10, 40000]] = pair  # NaN in an earlier block than the maximum
    large[2, [40001, 40000]] = pair  # NaN after the maximum in the same block
    large[3, [65000, 35000]] = nan  # NaN in two blocks
    for values in (small, large):
        for dtype in (torch.float32, torch.bfloat16):
            logits = values.to(dtype).unsqueeze(0)
            target = torch.zeros(logits.shape[:-1], dtype=torch.long, device="cuda")
            _, argmax = parallel_cross_entropy(logits, target, return_argmax=True)
            torch.testing.assert_close(argmax, torch.argmax(logits, dim=-1), rtol=0, atol=0)


def _masked_logits(n_rows, vocab, dtype, seed):
    """Logits with masked (-inf) entries and a finite maximum in every row, and targets that are
    unmasked. The masks are laid out against the blocks of the single-rank forward kernel: rows
    whose first or last block is masked entirely, rows that keep only one or a few logits, and
    rows masked elsewhere. Row patterns repeat every eight rows."""

    block = triton_cross_entropy._FWD_BLOCK_SIZE
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randn((n_rows, vocab), device="cuda", generator=generator)
    values[0::8, :block] = -math.inf  # the first block is masked
    values[1::8, : vocab // 2] = -math.inf  # the first half is masked
    values[2::8, :-1] = -math.inf  # only the last logit is unmasked
    values[3::8, :] = -math.inf
    values[3::8, block + 4] = 0.0  # only one logit in the second block is unmasked
    values[4::8, ::2] = -math.inf  # no block is masked entirely
    values[5::8, -block:] = -math.inf  # the last block is masked
    values[6::8, :-100] = -math.inf  # only the last 100 logits are unmasked
    values = values.to(dtype)
    target = torch.multinomial(values.isfinite().float(), 1, generator=generator).squeeze(-1)
    return values, target


def _masked_reference(values, target, label_smoothing, reduce_loss, loss_grad):
    """Loss and gradient of torch.nn.functional.cross_entropy in FP64."""
    logits = values.double().reshape(-1, values.shape[-1]).requires_grad_()
    loss = torch.nn.functional.cross_entropy(
        logits,
        target.reshape(-1),
        label_smoothing=label_smoothing,
        reduction="mean" if reduce_loss else "none",
    ).reshape(loss_grad.shape)
    loss.backward(loss_grad.double())
    return loss.detach(), logits.grad.reshape(values.shape)


@pytest.mark.parametrize("vocab", [8192, 12288, 70000, 129280])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_parallel_cross_entropy_masked_logits(
    vocab, dtype, reduce_loss, label_smoothing, overwrite_input
):
    """Masked (-inf) logits give the loss and gradient of PyTorch, including rows whose first
    blocks are masked entirely. With label smoothing the loss of a row with masked logits is
    +inf, as in PyTorch, and its gradient is finite."""

    values, target = _masked_logits(16, vocab, dtype, seed=vocab)
    values, target = values.reshape(2, 8, vocab), target.reshape(2, 8)
    target[1, 7] = -100
    loss_grad = (
        torch.full((1,), 0.37, device="cuda")
        if reduce_loss
        else torch.linspace(0.5, 1.5, target.numel(), device="cuda").reshape(target.shape)
    )
    ref_loss, ref_grad = _masked_reference(values, target, label_smoothing, reduce_loss, loss_grad)

    results = []
    for return_argmax in (False, True):
        logits = values.clone().requires_grad_()
        out = parallel_cross_entropy(
            logits,
            target,
            label_smoothing,
            reduce_loss,
            overwrite_input=overwrite_input,
            return_argmax=return_argmax,
        )
        loss, argmax = out if return_argmax else (out, None)
        loss.backward(loss_grad)
        results.append((loss.detach(), logits.grad, argmax))
    (loss, grad, _), (argmax_loss, argmax_grad, argmax) = results

    assert grad.isfinite().all()
    torch.testing.assert_close(loss, ref_loss.float(), **dtype_tols(torch.float32))
    torch.testing.assert_close(grad, ref_grad.to(dtype), **dtype_tols(dtype))
    torch.testing.assert_close(argmax, torch.argmax(values, dim=-1), rtol=0, atol=0)
    torch.testing.assert_close(argmax_loss, loss, rtol=0, atol=0)
    torch.testing.assert_close(argmax_grad, grad, rtol=0, atol=0)


@pytest.mark.parametrize("vocab", [4096, 8192, 70000])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_parallel_cross_entropy_fully_masked_row(vocab, dtype):
    """A row whose logits are all -inf gets a NaN loss and gradient, as in PyTorch, without
    affecting the other rows. Its argmax is 0, and an ignored one gets a zero loss and
    gradient."""

    values = torch.randn((1, 4, vocab), device="cuda").to(dtype)
    values[0, 1:3] = -math.inf
    target = torch.tensor([[1, 2, -100, 3]], device="cuda")
    for return_argmax in (False, True):
        logits = values.clone().requires_grad_()
        out = parallel_cross_entropy(logits, target, return_argmax=return_argmax)
        loss, argmax = out if return_argmax else (out, None)
        loss.backward(torch.ones_like(loss))
        ref_loss = torch.nn.functional.cross_entropy(
            values[0].double(), target[0], reduction="none"
        )
        assert ref_loss[1].isnan()
        assert loss[0, 1].isnan() and logits.grad[0, 1].isnan().all()
        assert loss[0, 2] == 0 and (logits.grad[0, 2] == 0).all()
        assert loss[0, [0, 3]].isfinite().all() and logits.grad[0, [0, 3]].isfinite().all()
        if return_argmax:
            torch.testing.assert_close(argmax, torch.argmax(values, dim=-1), rtol=0, atol=0)


mxfp8_available, reason_for_no_mxfp8 = is_mxfp8_available(return_reason=True)
_MXFP8_DTYPES = {"e4m3": te.DType.kFloat8E4M3, "e5m2": te.DType.kFloat8E5M2}
_MXFP8_BUFFERS = (
    "_rowwise_data",
    "_rowwise_scale_inv",
    "_columnwise_data",
    "_columnwise_scale_inv",
)


@pytest.fixture
def mxfp8_kernel_launches(monkeypatch):
    """Counts the launches of the fused MXFP8 backward kernel, so that tests can tell the fused
    path from the fallback, which writes the same bytes."""
    counter = KernelLaunchCounter(triton_cross_entropy.cross_entropy_backward_mxfp8_kernel)
    monkeypatch.setattr(triton_cross_entropy, "cross_entropy_backward_mxfp8_kernel", counter)
    return counter


def _heavy_tailed_logits(shape, seed):
    """BF16 logits whose MXFP8 block scales vary across the row."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(shape, device="cuda", generator=generator) * 3
    logits[..., :64] *= 8
    return logits.to(torch.bfloat16)


def _assert_same_mxfp8_bytes(grad, ref):
    """Same data and scale inverses. Only the valid part of compact scale inverses is compared,
    since the quantizer leaves the padding of its scale layout uninitialized. Swizzled scale
    inverses are compared entirely, so their shapes must not need padding."""
    assert isinstance(grad, MXFP8Tensor), type(grad)
    assert grad._with_gemm_swizzled_scales == ref._with_gemm_swizzled_scales
    rows = math.prod(grad.shape[:-1])
    cols = grad.shape[-1]
    valid = {
        "_rowwise_scale_inv": (rows, math.ceil(cols / 32)),
        "_columnwise_scale_inv": (math.ceil(rows / 32), cols),
    }
    for name in _MXFP8_BUFFERS:
        a, b = getattr(grad, name), getattr(ref, name)
        assert (a is None) == (b is None), name
        if a is None:
            continue
        assert a.shape == b.shape, (name, a.shape, b.shape)
        if name in valid and not grad._with_gemm_swizzled_scales:
            a, b = a[: valid[name][0], : valid[name][1]], b[: valid[name][0], : valid[name][1]]
        torch.testing.assert_close(a.view(torch.uint8), b.view(torch.uint8), rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize(
    "shape",
    [
        (2, 64, 4096),
        (512, 1, 129280),
        (128, 2, 32000),
        (128, 1, 50304),
        (96, 1, 4096),
        (128, 1, 4000),
    ],
    # 50304 is a multiple of 128 but not of 256: 128-column tiles.
    ids=["v4096", "v129280", "v32000", "v50304_cols128", "rows96_fallback", "v4000_fallback"],
)
@pytest.mark.parametrize("fp8_dtype", ["e4m3", "e5m2"])
@pytest.mark.parametrize("usage", ["both", "rowwise", "columnwise"])
@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_parallel_cross_entropy_mxfp8_grad(
    shape, fp8_dtype, usage, reduce_loss, label_smoothing, overwrite_input, mxfp8_kernel_launches
):
    """The MXFP8 gradient has the bytes of the BF16 gradient quantized by the quantizer, and
    the loss is unchanged. Shapes the fused kernel supports are written by it."""

    values = _heavy_tailed_logits(shape, seed=sum(shape))
    target = torch.randint(0, shape[-1], shape[:-1], device="cuda")
    target.view(-1)[:3] = -100

    def run(grad_quantizer):
        logits = values.clone().requires_grad_()
        loss = parallel_cross_entropy(
            logits,
            target,
            label_smoothing,
            reduce_loss,
            overwrite_input=overwrite_input,
            grad_quantizer=grad_quantizer,
        )
        external_grad = (
            torch.full_like(loss, 0.37)
            if reduce_loss
            else torch.linspace(0.5, 1.5, loss.numel(), device="cuda").reshape(loss.shape)
        )
        loss.backward(external_grad)
        return loss.detach(), logits.grad

    quantizer = MXFP8Quantizer(
        _MXFP8_DTYPES[fp8_dtype],
        rowwise=usage != "columnwise",
        columnwise=usage != "rowwise",
    )
    ref_loss, ref_grad = run(None)
    loss, grad = run(quantizer)

    fused = math.prod(shape[:-1]) % 128 == 0 and shape[-1] % 128 == 0
    assert mxfp8_kernel_launches.launches == int(fused)
    torch.testing.assert_close(loss, ref_loss, rtol=0, atol=0)
    _assert_same_mxfp8_bytes(grad, quantizer(ref_grad))
    # The dequantized gradient is the BF16 gradient up to the MXFP8 rounding error: relative
    # for normal FP8 values, and absolute (below 2^-16 of the largest magnitude) for values
    # that are subnormal or flushed to zero in FP8.
    rel_err = 2.0**-3 if fp8_dtype == "e4m3" else 2.0**-2
    abs_err = ref_grad.abs().max().item() * 2.0**-16
    torch.testing.assert_close(grad.dequantize(), ref_grad, rtol=rel_err, atol=abs_err)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("vocab", [8192, 129280])
@pytest.mark.parametrize("fp8_dtype", ["e4m3", "e5m2"])
@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_parallel_cross_entropy_mxfp8_grad_masked_logits(
    vocab, fp8_dtype, reduce_loss, label_smoothing, overwrite_input, mxfp8_kernel_launches
):
    """With masked (-inf) logits, the MXFP8 gradient has the bytes of the BF16 gradient
    quantized by the quantizer, and both match PyTorch."""

    values, target = _masked_logits(128, vocab, torch.bfloat16, seed=vocab + 1)
    values, target = values.reshape(128, 1, vocab), target.reshape(128, 1)
    target[:3] = -100
    loss_grad = (
        torch.full((1,), 0.37, device="cuda")
        if reduce_loss
        else torch.linspace(0.5, 1.5, target.numel(), device="cuda").reshape(target.shape)
    )

    def run(grad_quantizer):
        logits = values.clone().requires_grad_()
        loss = parallel_cross_entropy(
            logits,
            target,
            label_smoothing,
            reduce_loss,
            overwrite_input=overwrite_input,
            grad_quantizer=grad_quantizer,
        )
        loss.backward(loss_grad)
        return loss.detach(), logits.grad

    quantizer = MXFP8Quantizer(_MXFP8_DTYPES[fp8_dtype])
    ref_loss, ref_grad = run(None)
    loss, grad = run(quantizer)

    assert mxfp8_kernel_launches.launches == 1
    torch.testing.assert_close(loss, ref_loss, rtol=0, atol=0)
    _assert_same_mxfp8_bytes(grad, quantizer(ref_grad))
    assert grad.dequantize().isfinite().all()
    torch_loss, torch_grad = _masked_reference(
        values, target, label_smoothing, reduce_loss, loss_grad
    )
    torch.testing.assert_close(loss, torch_loss.float(), **dtype_tols(torch.float32))
    torch.testing.assert_close(
        ref_grad, torch_grad.to(torch.bfloat16), **dtype_tols(torch.bfloat16)
    )


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
def test_parallel_cross_entropy_mxfp8_grad_smoothed_rounding(reduce_loss, mxfp8_kernel_launches):
    """The fused kernel rounds the smoothed derivative as the BF16 backward does. With unit-scale
    logits, the softmax term is comparable to the smoothing term across the vocabulary, so a
    difference in the last FP32 bit of the derivative would likely change some of the 33M MXFP8
    bytes. The heavy-tailed logits of the other tests make most smoothed derivatives exactly
    -eps times the loss gradient, which hides such differences."""

    shape = (1024, 1, 32000)
    generator = torch.Generator(device="cuda").manual_seed(0)
    values = torch.randn(shape, device="cuda", generator=generator).to(torch.bfloat16)
    target = torch.randint(0, shape[-1], shape[:-1], device="cuda", generator=generator)
    loss_grad = (
        torch.full((1,), 0.37, device="cuda")
        if reduce_loss
        else torch.linspace(0.5, 1.5, target.numel(), device="cuda").reshape(target.shape)
    )

    def run(grad_quantizer):
        logits = values.clone().requires_grad_()
        loss = parallel_cross_entropy(
            logits, target, 0.1, reduce_loss, grad_quantizer=grad_quantizer
        )
        loss.backward(loss_grad)
        return logits.grad

    quantizer = MXFP8Quantizer(te.DType.kFloat8E4M3)
    ref_grad = run(None)
    grad = run(quantizer)

    assert mxfp8_kernel_launches.launches == 1
    _assert_same_mxfp8_bytes(grad, quantizer(ref_grad))


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_parallel_cross_entropy_mxfp8_grad_dispatch(mxfp8_kernel_launches):
    """Inputs the fused kernel does not write still return the quantized gradient, and a
    non-contiguous BF16 input is fused, since forward saves a contiguous copy of it."""

    values = torch.randn(2, 64, 4096, device="cuda")
    target = torch.randint(0, 4096, (2, 64), device="cuda")
    quantizer = MXFP8Quantizer(te.DType.kFloat8E4M3)
    # An FP32 input falls back; a non-contiguous BF16 input is fused. torch.autograd.grad
    # returns the gradient as the loss returns it (AccumulateGrad would re-layout it for the
    # non-contiguous leaf).
    for logits_values, fused in (
        (values, False),
        (values.to(torch.bfloat16).transpose(0, 1), True),
    ):
        assert logits_values.is_contiguous() == (not fused)
        logits_target = target.reshape(logits_values.shape[:-1])
        logits = logits_values.clone().requires_grad_()
        (ref_grad,) = torch.autograd.grad(
            parallel_cross_entropy(logits, logits_target).sum(), logits
        )
        launches = mxfp8_kernel_launches.launches
        (grad,) = torch.autograd.grad(
            parallel_cross_entropy(logits, logits_target, grad_quantizer=quantizer).sum(), logits
        )
        assert mxfp8_kernel_launches.launches - launches == int(fused)
        _assert_same_mxfp8_bytes(grad, quantizer(ref_grad))


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize(
    "shape",
    [(2, 64, 4096), (512, 1, 129280), (128, 1, 50304)],
    ids=["v4096", "v129280", "v50304_cols128"],
)
@pytest.mark.parametrize("fp8_dtype", ["e4m3", "e5m2"])
@pytest.mark.parametrize("usage", ["both", "rowwise", "columnwise"])
def test_parallel_cross_entropy_mxfp8_grad_swizzled_scales(
    shape, fp8_dtype, usage, mxfp8_kernel_launches
):
    """A quantizer set up as a linear layer sets up its own (internal, GEMM-swizzled scales) is
    fused and left unchanged, and the gradient has the bytes of the BF16 gradient quantized
    with GEMM-swizzled scales."""

    values = _heavy_tailed_logits(shape, seed=sum(shape))
    target = torch.randint(0, shape[-1], shape[:-1], device="cuda")
    target.view(-1)[:3] = -100
    quantizer = MXFP8Quantizer(
        _MXFP8_DTYPES[fp8_dtype],
        rowwise=usage != "columnwise",
        columnwise=usage != "rowwise",
    )
    quantizer.internal = True
    quantizer.optimize_for_gemm = True

    logits = values.clone().requires_grad_()
    (ref_grad,) = torch.autograd.grad(parallel_cross_entropy(logits, target).sum(), logits)
    (grad,) = torch.autograd.grad(
        parallel_cross_entropy(logits, target, grad_quantizer=quantizer).sum(), logits
    )

    assert mxfp8_kernel_launches.launches == 1
    assert quantizer.internal and quantizer.optimize_for_gemm
    assert grad._with_gemm_swizzled_scales
    reference = copy.copy(quantizer)
    reference.internal = False
    _assert_same_mxfp8_bytes(grad, reference(ref_grad))


def test_get_cross_entropy_grad_quantizer():
    """The quantizer is the MXFP8 output-gradient quantizer of a linear layer under the
    recipe, and None if the loss cannot write that gradient."""

    for fp8_format, fp8_dtype in (
        (Format.E4M3, te.DType.kFloat8E4M3),
        (Format.HYBRID, te.DType.kFloat8E5M2),
    ):
        quantizer = get_cross_entropy_grad_quantizer(MXFP8BlockScaling(fp8_format=fp8_format))
        assert type(quantizer) is MXFP8Quantizer  # pylint: disable=unidiomatic-typecheck
        assert quantizer.dtype == fp8_dtype
        assert quantizer.optimize_for_gemm and not quantizer.with_2d_quantization

    def qfactory(role):
        if role is not None and role.tensor_type == "grad_output" and role.name == "lm_head":
            # The linear layer sets the usages itself, and so does the loss.
            return MXFP8Quantizer(te.DType.kFloat8E5M2, columnwise=False)
        return MXFP8Quantizer(te.DType.kFloat8E4M3)

    custom = CustomRecipe(qfactory=qfactory)
    lm_head_quantizer = get_cross_entropy_grad_quantizer(custom, name="lm_head")
    assert lm_head_quantizer.dtype == te.DType.kFloat8E5M2
    assert lm_head_quantizer.rowwise_usage and lm_head_quantizer.columnwise_usage
    assert get_cross_entropy_grad_quantizer(custom).dtype == te.DType.kFloat8E4M3

    assert get_cross_entropy_grad_quantizer(None) is None
    assert (
        get_cross_entropy_grad_quantizer(MXFP8BlockScaling(backward_override="high_precision"))
        is None
    )
    assert get_cross_entropy_grad_quantizer(DelayedScaling()) is None
    assert get_cross_entropy_grad_quantizer(Float8CurrentScaling()) is None

    def fp8_qfactory(role):  # pylint: disable=unused-argument
        return Float8CurrentScalingQuantizer(te.DType.kFloat8E4M3, device="cuda")

    assert get_cross_entropy_grad_quantizer(CustomRecipe(qfactory=fp8_qfactory)) is None


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("fp8_format", [Format.E4M3, Format.HYBRID], ids=["e4m3", "hybrid"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_parallel_cross_entropy_mxfp8_grad_lm_head(
    fp8_format, label_smoothing, overwrite_input, mxfp8_kernel_launches
):
    """An MXFP8 linear layer followed by the loss gets the same input and weight gradients when
    the loss returns the MXFP8 gradient of the logits, quantized as the layer's recipe
    quantizes it. The loss runs outside the layer's autocast."""

    tokens, hidden, vocab = 512, 1024, 32768
    torch.manual_seed(0)
    linear = te.Linear(hidden, vocab, bias=False, params_dtype=torch.bfloat16, device="cuda")
    inp = torch.randn(tokens, 1, hidden, device="cuda", dtype=torch.bfloat16)
    target = torch.randint(0, vocab, (tokens, 1), device="cuda")
    recipe = MXFP8BlockScaling(fp8_format=fp8_format)

    def run(grad_quantizer):
        linear.weight.grad = None
        x = inp.clone().requires_grad_()
        with te.autocast(enabled=True, recipe=recipe):
            logits = linear(x)
        loss = parallel_cross_entropy(
            logits,
            target,
            label_smoothing,
            overwrite_input=overwrite_input,
            grad_quantizer=grad_quantizer,
        )
        loss.sum().backward()
        return loss.detach(), x.grad, linear.weight.grad.clone()

    ref = run(None)
    out = run(get_cross_entropy_grad_quantizer(recipe))
    assert mxfp8_kernel_launches.launches == 1
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("case", ["other_fp8_dtype", "missing_usage", "backward_override"])
@pytest.mark.parametrize("module", ["linear", "layernorm_linear", "layernorm_mlp"])
def test_parallel_cross_entropy_grad_quantizer_mismatch(case, module):
    """A layer whose backward does not use the quantized gradient as is (another FP8 dtype, a
    gradient without the column-wise data for wgrad, or a backward that is not quantized)
    warns, dequantizes it, and gets the gradients it gets for the dequantized gradient."""

    tokens, hidden, vocab = 256, 512, 4096
    if case == "other_fp8_dtype":
        recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
        quantizer = MXFP8Quantizer(te.DType.kFloat8E5M2)
    elif case == "missing_usage":
        recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
        quantizer = MXFP8Quantizer(te.DType.kFloat8E4M3, columnwise=False)
    else:
        recipe = MXFP8BlockScaling(backward_override="high_precision")
        quantizer = MXFP8Quantizer(te.DType.kFloat8E4M3)
    skip_unsupported_backward_override(module, recipe, recipe.backward_override)

    torch.manual_seed(0)
    kwargs = {"bias": False, "params_dtype": torch.bfloat16, "device": "cuda"}
    if module == "linear":
        layer = te.Linear(hidden, vocab, **kwargs)
    elif module == "layernorm_linear":
        layer = te.LayerNormLinear(hidden, vocab, **kwargs)
    else:
        # The output of the MLP has the size of its input.
        hidden = vocab
        layer = te.LayerNormMLP(hidden, 512, **kwargs)
    inp = torch.randn(tokens, 1, hidden, device="cuda", dtype=torch.bfloat16)
    target = torch.randint(0, vocab, (tokens, 1), device="cuda")

    def forward():
        layer.zero_grad(set_to_none=True)
        x = inp.clone().requires_grad_()
        with te.autocast(enabled=True, recipe=recipe):
            logits = layer(x)
        return x, logits

    def grads(x):
        return [x.grad] + [param.grad.clone() for param in layer.parameters()]

    x, logits = forward()
    with pytest.warns(UserWarning, match="dequantizing it"):
        parallel_cross_entropy(logits, target, grad_quantizer=quantizer).sum().backward()
    out = grads(x)

    x, logits = forward()
    detached = logits.detach().requires_grad_()
    (grad,) = torch.autograd.grad(parallel_cross_entropy(detached, target).sum(), detached)
    logits.backward(quantizer(grad).dequantize())
    ref = grads(x)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_quantized_grad_output_matches():
    """A layer's backward uses a gradient that arrives quantized as is only if it is MXFP8 or
    per-tensor FP8 with the FP8 dtype and scale layout of the layer's own quantizer, and has
    the data the backward reads: row-wise, and column-wise if wgrad is computed."""

    def quantizer(fp8_dtype=te.DType.kFloat8E4M3, *, columnwise=True, swizzled=True):
        q = MXFP8Quantizer(fp8_dtype, columnwise=columnwise)
        q.optimize_for_gemm = swizzled
        return q

    def grad(grad_quantizer=None, **kwargs):
        if grad_quantizer is None:
            grad_quantizer = quantizer(**kwargs)
        return grad_quantizer.make_empty((128, 1, 256), dtype=torch.bfloat16, device="cuda")

    def matches(grad_output, layer_quantizer, *, requires_wgrad=True):
        return _quantized_grad_output_matches(
            grad_output, layer_quantizer, requires_wgrad=requires_wgrad
        )

    assert matches(grad(), quantizer())
    assert matches(grad(), quantizer(), requires_wgrad=False)
    # A layer that keeps compact scales (to all-gather the gradient) cannot read swizzled ones,
    # but the GEMM of a layer that wants swizzled scales swizzles compact ones itself.
    assert not matches(grad(), quantizer(swizzled=False))
    assert matches(grad(swizzled=False), quantizer())
    # A gradient without the column-wise data for wgrad. The layer's quantizer usage does not
    # matter: it may be narrowed for communication, while the wgrad path still reads the
    # gradient as it arrived.
    assert not matches(grad(columnwise=False), quantizer())
    assert not matches(grad(columnwise=False), quantizer(columnwise=False))
    assert matches(grad(columnwise=False), quantizer(), requires_wgrad=False)
    # Another FP8 dtype or format
    assert not matches(grad(), quantizer(te.DType.kFloat8E5M2))
    current_scaling = Float8CurrentScalingQuantizer(te.DType.kFloat8E4M3, device="cuda")
    assert not matches(grad(), current_scaling)
    # Per-tensor FP8, as FP8 attention returns it, makes its column-wise data from its data.
    assert matches(grad(current_scaling), current_scaling)
    e5m2_current_scaling = Float8CurrentScalingQuantizer(te.DType.kFloat8E5M2, device="cuda")
    assert not matches(grad(current_scaling), e5m2_current_scaling)
    # Formats that depend on quantizer settings the tensor does not record, such as NVFP4's
    # random Hadamard transform, are never used as is.
    nvfp4 = NVFP4Quantizer()
    assert not matches(grad(nvfp4), nvfp4)
    blockwise = Float8BlockQuantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    assert not matches(grad(blockwise), blockwise)
    # Layers without a quantizer of a fixed format
    assert not matches(grad(), None)
    assert not matches(grad(), IdentityQuantizer())
    hybrid = HybridQuantizer(rowwise_quantizer=quantizer(), columnwise_quantizer=quantizer())
    assert not matches(grad(), hybrid)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("masked", [False, True], ids=["dense", "masked"])
def test_parallel_cross_entropy_mxfp8_grad_cuda_graph(masked):
    """The MXFP8 backward is CUDA graph capturable, also when the replayed logits are masked."""

    shape = (256, 1, 8192)
    static_values = _heavy_tailed_logits(shape, seed=4)
    static_target = torch.randint(0, shape[-1], shape[:-1], device="cuda")
    quantizer = MXFP8Quantizer(te.DType.kFloat8E4M3)
    buffer = torch.empty_like(static_values)
    outputs = {}

    def step():
        buffer.copy_(static_values)
        logits = buffer.detach().requires_grad_()
        loss = parallel_cross_entropy(
            logits, static_target, overwrite_input=True, grad_quantizer=quantizer
        )
        outputs["grad"] = torch.autograd.grad(loss.sum(), logits)[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    if masked:
        values, target = _masked_logits(shape[0], shape[-1], torch.bfloat16, seed=5)
        static_values.copy_(values.reshape(shape))
        static_target.copy_(target.reshape(shape[:-1]))
    else:
        static_values.copy_(_heavy_tailed_logits(shape, seed=5))
        static_target.copy_(torch.randint(0, shape[-1], shape[:-1], device="cuda"))
    graph.replay()
    logits = static_values.clone().requires_grad_()
    parallel_cross_entropy(logits, static_target).sum().backward()
    _assert_same_mxfp8_bytes(outputs["grad"], quantizer(logits.grad))
    assert outputs["grad"].dequantize().isfinite().all()


def test_parallel_cross_entropy_leading_neg_inf_block():
    """A masked prefix contributes zero mass, but a NaN in that prefix propagates."""
    vocab = 32768 + 8
    logits = torch.full((1, 2, vocab), float("-inf"), device="cuda", dtype=torch.float32)
    logits[..., -8:] = 0.0
    logits[0, 1, 0] = float("nan")
    logits.requires_grad_()
    target = torch.full((1, 2), vocab - 1, device="cuda", dtype=torch.long)

    loss = parallel_cross_entropy(logits, target)
    loss.backward(torch.ones_like(loss))

    expected_loss = logits.new_tensor([[math.log(8), float("nan")]])
    expected_grad = torch.zeros_like(logits)
    expected_grad[0, 0, -8:] = 1 / 8
    expected_grad[0, 0, -1] -= 1
    expected_grad[0, 1] = float("nan")
    torch.testing.assert_close(loss, expected_loss, equal_nan=True)
    torch.testing.assert_close(logits.grad, expected_grad, equal_nan=True)


class _CountLaunches:
    """Stand-in for a Triton kernel that counts its launches."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.launches = 0

    def __getitem__(self, grid):
        self.launches += 1
        return self.kernel[grid]


def _spy_backward_kernels(monkeypatch):
    """Count launches of the row and the chunked backward kernel."""

    row = _CountLaunches(triton_cross_entropy.cross_entropy_backward_kernel)
    chunked = _CountLaunches(triton_cross_entropy.cross_entropy_backward_chunked_kernel)
    monkeypatch.setattr(triton_cross_entropy, "cross_entropy_backward_kernel", row)
    monkeypatch.setattr(triton_cross_entropy, "cross_entropy_backward_chunked_kernel", chunked)
    return row, chunked


def _bits(tensor):
    """The raw bits of a BF16 or FP32 tensor, for exact comparisons (NaN included)."""

    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _chunked_bwd_logits(shape, dtype):
    """Logits whose rows exercise the per-element edge cases of the backward."""

    torch.manual_seed(2024)
    values = torch.randn(shape, device="cuda") * 3
    vocab = shape[-1]
    values[0, 0] = -110.0  # exp(x - m) underflows to subnormals and zero ...
    values[0, 0, 5] = 0.0  # ... next to the maximum
    values[0, 1] = torch.linspace(-150.0, 0.0, vocab, device="cuda")
    values[0, 2] = 0.0  # a constant row
    values[1, 0, vocab // 2] = float("nan")  # a NaN row
    values[1, 1, vocab - 1] = float("inf")  # an infinite maximum
    return values.to(dtype)


def _chunked_bwd_targets(shape, ignore_idx=-100):
    """Targets on chunk edges, at both ends of the vocabulary and ignored rows."""

    vocab = shape[-1]
    target = torch.randint(0, vocab, shape[:-1], device="cuda")
    flat = target.view(-1)
    edges = [0, vocab - 1, 2047, 2048, 4095, 4096, 4097, 8191, 8192]
    edges = [c for c in edges if c < vocab]
    flat[3 : 3 + len(edges)] = torch.tensor(edges, device="cuda")
    flat[-1] = ignore_idx
    flat[-4] = ignore_idx
    return target


def _ce_loss_and_grad(values, target, label_smoothing, reduce_loss, overwrite_input):
    logits = values.clone().requires_grad_()
    loss = parallel_cross_entropy(
        logits, target, label_smoothing, reduce_loss, overwrite_input=overwrite_input
    )
    torch.manual_seed(5)
    external_grad = torch.rand_like(loss) + 0.5
    loss.backward(external_grad)
    return loss.detach(), logits.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("vocab", [128256, 50257, 8192, 4097, 1000])
@pytest.mark.parametrize("reduce_loss", [False, True], ids=["none", "mean"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
@pytest.mark.parametrize("overwrite_input", [False, True], ids=["safe", "destructive"])
def test_chunked_backward_is_bitwise_identical(
    monkeypatch, dtype, vocab, reduce_loss, label_smoothing, overwrite_input
):
    """NVTE_CROSS_ENTROPY_CHUNKED_BWD=1 launches the chunked backward kernel and gives the bits of
    the row kernel's gradient, with ignored rows, targets on chunk edges, subnormal, NaN and
    infinite values, label smoothing and a reduced loss."""

    shape = (3, 7, vocab)
    values = _chunked_bwd_logits(shape, dtype)
    target = _chunked_bwd_targets(shape)

    row, chunked = _spy_backward_kernels(monkeypatch)
    monkeypatch.delenv("NVTE_CROSS_ENTROPY_CHUNKED_BWD", raising=False)
    ref_loss, ref_grad = _ce_loss_and_grad(
        values, target, label_smoothing, reduce_loss, overwrite_input
    )
    assert (row.launches, chunked.launches) == (1, 0)

    monkeypatch.setenv("NVTE_CROSS_ENTROPY_CHUNKED_BWD", "1")
    loss, grad = _ce_loss_and_grad(values, target, label_smoothing, reduce_loss, overwrite_input)
    assert (row.launches, chunked.launches) == (1, 1)

    assert torch.equal(_bits(loss), _bits(ref_loss))
    assert torch.equal(_bits(grad), _bits(ref_grad))
    # The special rows really occur.
    assert torch.isnan(grad[1, 0]).any()
    assert (grad[2, 6] == 0).all() and (grad[2, 3] == 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1], ids=["plain", "smoothed"])
def test_chunked_backward_vocab_shard(monkeypatch, dtype, rank, label_smoothing):
    """With a vocabulary shard (tensor parallelism), the chunked kernel subtracts the target term
    only on the rank that holds the target column, as the row kernel does."""

    world_size, vocab = 3, 9000
    shape = (2, 9, vocab)
    values = _chunked_bwd_logits(shape, dtype)
    target = torch.randint(0, world_size * vocab, shape[:-1], device="cuda")
    target.view(-1)[:6] = torch.tensor(
        [rank * vocab, rank * vocab + vocab - 1, rank * vocab + 4096, 0, 2 * vocab, -100],
        device="cuda",
    )
    _, saved, stats, target, n_non_ignore, _, _, _ = triton_cross_entropy.cross_entropy_forward(
        values.clone(), target, label_smoothing, False, None, -100, True
    )
    grad_output = torch.rand(shape[:-1], device="cuda")

    row, chunked = _spy_backward_kernels(monkeypatch)
    grads = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("NVTE_CROSS_ENTROPY_CHUNKED_BWD", mode)
        grads[mode] = triton_cross_entropy.cross_entropy_backward(
            saved.clone(),
            stats,
            target,
            n_non_ignore,
            grad_output,
            label_smoothing,
            False,
            rank,
            world_size,
            -100,
        )
    assert (row.launches, chunked.launches) == (1, 1)
    assert torch.equal(_bits(grads["1"]), _bits(grads["0"]))


def test_chunked_backward_cuda_graph(monkeypatch):
    """The chunked backward can be captured and replayed in a CUDA graph."""

    monkeypatch.setenv("NVTE_CROSS_ENTROPY_CHUNKED_BWD", "1")
    shape = (4, 3, 20000)
    values = _chunked_bwd_logits(shape, torch.bfloat16)
    target = _chunked_bwd_targets(shape)
    external_grad = torch.rand(shape[:-1], device="cuda") + 0.5

    def step(logits):
        loss = parallel_cross_entropy(logits, target, overwrite_input=True)
        loss.backward(external_grad)

    row, chunked = _spy_backward_kernels(monkeypatch)
    eager_logits = values.clone().requires_grad_()
    step(eager_logits)

    static_logits = values.clone().requires_grad_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(static_logits)
    torch.cuda.current_stream().wait_stream(stream)
    static_logits.grad = None
    with torch.no_grad():
        static_logits.copy_(values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step(static_logits)
    with torch.no_grad():
        static_logits.copy_(values)
    graph.replay()
    torch.cuda.synchronize()
    assert (row.launches, chunked.launches) == (0, 3)  # eager, warm-up, capture
    assert torch.equal(_bits(static_logits.grad), _bits(eager_logits.grad))


def test_chunked_backward_rejects_unknown_mode(monkeypatch):
    """NVTE_CROSS_ENTROPY_CHUNKED_BWD accepts 0 and 1 only."""

    monkeypatch.setenv("NVTE_CROSS_ENTROPY_CHUNKED_BWD", "2")
    logits = torch.randn(2, 3, 50, device="cuda", requires_grad=True)
    target = torch.zeros((2, 3), dtype=torch.int64, device="cuda")
    loss = parallel_cross_entropy(logits, target)
    with pytest.raises(ValueError, match="NVTE_CROSS_ENTROPY_CHUNKED_BWD"):
        loss.sum().backward()


def _lm_head_fp8_inputs(batch, seq, hidden, vocab, n_ignored=5, seed=1234):
    """Sequence-first LM-head inputs: [s * b, H] input, [V, H] weight, [b, s] targets."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    inp = torch.randn(seq * batch, hidden, generator=gen, device="cuda").to(torch.bfloat16)
    weight = (0.05 * torch.randn(vocab, hidden, generator=gen, device="cuda")).to(torch.bfloat16)
    target = torch.randint(0, vocab, (batch, seq), generator=gen, device="cuda")
    target[0, torch.randperm(seq, generator=gen, device="cuda")[:n_ignored]] = -100
    return inp, weight, target


def _reference_cross_entropy(logits, target, batch):
    """Per-token loss [b, s] and the gradient of its mean over tokens, rows in [s, b] order."""
    tgt = target.t().reshape(-1)
    ref_logits = logits.float().requires_grad_()
    loss = torch.nn.functional.cross_entropy(ref_logits, tgt, reduction="none")
    n_tokens = (tgt != -100).sum()
    (loss.sum() / n_tokens).backward()
    return loss.detach().reshape(-1, batch).t(), ref_logits.grad, 1.0 / n_tokens.float()


@pytest.mark.parametrize("vocab", [4000, 128256])
def test_cross_entropy_fp8_grad(vocab):
    """Loss as in float32 and an E4M3 row-scaled gradient within one E4M3 step of the exact one."""
    batch, seq = 2, 64
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, 256, vocab)
    logits = inp @ weight.t()
    ref_loss, ref_grad, grad_scale = _reference_cross_entropy(logits, target, batch)

    loss = torch.empty((batch, seq), dtype=torch.float32, device="cuda")
    scale = grad_scale.reshape(1).cuda()
    dlogits, row_scale = cross_entropy_fp8_grad(logits, target, loss, scale, batch)

    assert dlogits.dtype == torch.float8_e4m3fn and row_scale.shape == (seq * batch,)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    ignored = target.t().reshape(-1) == -100
    assert torch.all(row_scale[ignored] == 0) and torch.all(dlogits[ignored].float() == 0)
    grad = dlogits.float() * row_scale[:, None]
    # Stochastic rounding picks one of the two neighbouring E4M3 values: the error is below one
    # E4M3 step, 2^-3 relative for normal values and 2^-9 of the row scale for subnormal ones.
    bound = torch.maximum(ref_grad.abs() / 8, row_scale[:, None] / 512) * (1 + 1e-5) + 1e-12
    assert torch.all((grad - ref_grad).abs() <= bound)


def test_cross_entropy_fp8_grad_stochastic_rounding():
    """The rounding is reproducible from the generator state, fresh per call and unbiased."""
    batch, seq = 1, 32
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, 256, 4000, n_ignored=0)
    logits = inp @ weight.t()
    _, ref_grad, grad_scale = _reference_cross_entropy(logits, target, batch)
    loss = torch.empty((batch, seq), dtype=torch.float32, device="cuda")
    scale = grad_scale.reshape(1).cuda()

    torch.cuda.manual_seed(7)
    first, row_scale = cross_entropy_fp8_grad(logits, target, loss, scale, batch)
    second, _ = cross_entropy_fp8_grad(logits, target, loss, scale, batch)
    torch.cuda.manual_seed(7)
    repeat, _ = cross_entropy_fp8_grad(logits, target, loss, scale, batch)
    assert torch.equal(first.view(torch.uint8), repeat.view(torch.uint8))
    assert not torch.equal(first.view(torch.uint8), second.view(torch.uint8))

    draws = 256
    mean = torch.zeros_like(ref_grad)
    for _ in range(draws):
        dlogits, _ = cross_entropy_fp8_grad(logits, target, loss, scale, batch)
        mean += dlogits.float() * row_scale[:, None]
    mean /= draws
    single = (first.float() * row_scale[:, None] - ref_grad).norm()
    # Unbiased rounding: averaging N draws shrinks the error by about sqrt(N) = 16
    assert (mean - ref_grad).norm() < single / 8


@pytest.mark.parametrize("use_main_grad", [False, True], ids=["grad", "main_grad"])
def test_lm_head_fp8_backward(use_main_grad):
    """FP8 dgrad/wgrad against float32 GEMMs of the dequantized gradient."""
    batch, seq, hidden, vocab = 2, 128, 512, 4000
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, hidden, vocab)
    logits = inp @ weight.t()
    _, _, grad_scale = _reference_cross_entropy(logits, target, batch)
    loss = torch.empty((batch, seq), dtype=torch.float32, device="cuda")
    dlogits, row_scale = cross_entropy_fp8_grad(
        logits, target, loss, grad_scale.reshape(1).cuda(), batch
    )
    grad = dlogits.float() * row_scale[:, None]
    dgrad_scale = torch.tensor([0.5], device="cuda")
    ref_dgrad = (grad @ weight.float()) * 0.5
    ref_wgrad = grad.t() @ inp.float()

    main_grad = None
    if use_main_grad:
        main_grad = torch.randn(vocab, hidden, device="cuda")
        initial = main_grad.clone()
    dgrad, wgrad = lm_head_fp8_backward(
        inp, weight, dlogits, row_scale, dgrad_scale, main_grad=main_grad
    )
    if use_main_grad:
        assert wgrad is None
        wgrad = main_grad - initial
    else:
        assert wgrad.dtype == weight.dtype
    assert dgrad.dtype == inp.dtype

    def rel_err(a, b):
        return ((a.float() - b).norm() / b.norm()).item()

    # Per-tensor E4M3 weight (dgrad) and stochastically rounded E4M3 input (wgrad)
    assert rel_err(dgrad, ref_dgrad) < 0.05
    assert rel_err(wgrad, ref_wgrad) < 0.05

    if use_main_grad:
        # Accumulate and overwrite from the same generator state
        before = main_grad.clone()
        torch.cuda.manual_seed(11)
        lm_head_fp8_backward(inp, weight, dlogits, row_scale, dgrad_scale, main_grad, True)
        accumulated = main_grad.clone()
        torch.cuda.manual_seed(11)
        lm_head_fp8_backward(inp, weight, dlogits, row_scale, dgrad_scale, main_grad, False)
        torch.testing.assert_close(accumulated, before + main_grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("main_grad_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_lm_head_fp8_backward_wgrad_alpha(main_grad_dtype):
    """A power-of-two wgrad_alpha (e.g. a data-parallel 1/dp folded into the GEMM) equals scaling
    the written weight gradient afterwards, bitwise; the input gradient is unchanged."""
    batch, seq, hidden, vocab = 2, 128, 512, 4000
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, hidden, vocab)
    logits = inp @ weight.t()
    loss = torch.empty((batch, seq), dtype=torch.float32, device="cuda")
    scale = torch.tensor([1.0 / (batch * seq)], device="cuda")
    dlogits, row_scale = cross_entropy_fp8_grad(logits, target, loss, scale, batch)
    alpha = 2.0**-3

    def run(wgrad_alpha, main_grad):
        torch.cuda.manual_seed(13)
        return lm_head_fp8_backward(
            inp,
            weight,
            dlogits,
            row_scale,
            main_grad=main_grad,
            accumulate=False,
            wgrad_alpha=wgrad_alpha,
        )

    plain = torch.full((vocab, hidden), float("nan"), dtype=main_grad_dtype, device="cuda")
    scaled = torch.full_like(plain, float("nan"))
    dgrad_plain, _ = run(1.0, plain)
    dgrad_scaled, _ = run(alpha, scaled)
    assert torch.equal(dgrad_plain, dgrad_scaled)
    assert torch.equal(scaled, plain * alpha)

    _, wgrad_plain = run(1.0, None)
    _, wgrad_scaled = run(alpha, None)
    assert torch.equal(wgrad_scaled, wgrad_plain * alpha)


def test_lm_head_fp8_backward_cuda_graph():
    """A CUDA graph replay draws fresh rounding noise and equals eager execution from the same
    generator state."""
    batch, seq, hidden, vocab = 2, 64, 256, 4000
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, hidden, vocab)
    logits = inp @ weight.t()
    scale = torch.tensor([1.0 / (batch * seq)], device="cuda")
    loss = torch.empty((batch, seq), dtype=torch.float32, device="cuda")

    def step():
        dlogits, row_scale = cross_entropy_fp8_grad(logits, target, loss, scale, batch)
        return (dlogits,) + lm_head_fp8_backward(inp, weight, dlogits, row_scale)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = step()

    torch.cuda.manual_seed(5)
    graph.replay()
    first = [t.clone() for t in static_out]
    graph.replay()
    assert not torch.equal(first[0].view(torch.uint8), static_out[0].view(torch.uint8))
    assert not torch.equal(first[2], static_out[2])
    torch.cuda.manual_seed(5)
    eager = step()
    for a, b in zip(first, eager):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _lm_head_reference(inp, weight, target, batch):
    """Logits gradient of the mean loss from parallel_cross_entropy, and the GEMMs around it."""
    seq = target.shape[1]
    tgt = target.t().reshape(seq, batch)
    logits = torch.matmul(inp, weight.t()).view(seq, batch, -1).requires_grad_()
    loss = parallel_cross_entropy(logits, tgt)
    n_tokens = (tgt != -100).sum()
    inv = torch.ones((), device="cuda") / torch.clamp(n_tokens.float(), min=1.0)
    loss.backward(torch.where(tgt != -100, inv, torch.zeros((), device="cuda")))
    dlogits = logits.grad.view(seq * batch, -1)
    dgrad = torch.matmul(dlogits, weight)
    wgrad = (dlogits.float().t() @ inp.float()).to(weight.dtype)
    return loss.detach().t(), n_tokens, dgrad, wgrad


@pytest.mark.parametrize("batch,vocab", [(1, 4000), (2, 4000), (2, 128256)])
def test_lm_head_cross_entropy(batch, vocab):
    """Mean loss as parallel_cross_entropy computes it; input gradient bitwise equal."""
    seq, hidden = 64, 256
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, hidden, vocab)
    ref_loss, ref_n, ref_dgrad, ref_wgrad = _lm_head_reference(inp, weight, target, batch)

    x = inp.clone().requires_grad_()
    w = weight.clone().requires_grad_()
    loss, loss_sum, n_tokens = lm_head_cross_entropy(x, w, target, batch_size=batch)
    loss.backward()

    assert n_tokens.item() == ref_n.item()
    torch.testing.assert_close(loss_sum, ref_loss.sum(), rtol=1e-6, atol=0)
    torch.testing.assert_close(loss, ref_loss.sum() / ref_n, rtol=1e-6, atol=0)
    torch.testing.assert_close(x.grad, ref_dgrad, rtol=0, atol=0)
    torch.testing.assert_close(w.grad, ref_wgrad, **dtype_tols(torch.bfloat16))


def test_lm_head_cross_entropy_loss_grad_scale():
    """A power-of-two loss gradient scales the input gradient exactly."""
    batch, seq, hidden, vocab = 2, 64, 256, 4000
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, hidden, vocab)
    grads = []
    for factor in (1.0, 4.0):
        x = inp.clone().requires_grad_()
        loss, _, _ = lm_head_cross_entropy(x, weight, target, batch_size=batch)
        (loss * factor).backward()
        grads.append(x.grad)
    torch.testing.assert_close(grads[1], grads[0] * 4, rtol=0, atol=0)


@pytest.mark.parametrize("overwrite", [False, True], ids=["accumulate", "overwrite"])
@pytest.mark.parametrize("main_grad_scale", [None, 0.5])
def test_lm_head_cross_entropy_main_grad(overwrite, main_grad_scale):
    """Weight gradient written into main_grad (Megatron-LM gradient accumulation fusion)."""
    batch, seq, hidden, vocab = 2, 64, 256, 4000
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, hidden, vocab)
    _, _, _, ref_wgrad = _lm_head_reference(inp, weight, target, batch)

    w = torch.nn.Parameter(weight.clone())
    w.main_grad = torch.randn(vocab, hidden, device="cuda")
    w.grad_added_to_main_grad = False
    initial = w.main_grad.clone()
    if overwrite:
        w.overwrite_main_grad = True
    if main_grad_scale is not None:
        w.main_grad_scale = main_grad_scale
    loss, _, _ = lm_head_cross_entropy(
        inp.clone().requires_grad_(), w, target, batch_size=batch, fuse_wgrad_accumulation=True
    )
    loss.backward()

    expected = ref_wgrad.float() * (main_grad_scale or 1.0)
    if not overwrite:
        expected = expected + initial
    torch.testing.assert_close(w.main_grad, expected, rtol=2e-2, atol=1e-4)
    assert w.grad_added_to_main_grad
    assert getattr(w, "main_grad_scale_applied", False) == (main_grad_scale is not None)


def test_lm_head_cross_entropy_fp8_backward():
    """FP8 backward GEMMs within FP8 error of the BF16 ones."""
    batch, seq, hidden, vocab = 2, 128, 512, 4000
    inp, weight, target = _lm_head_fp8_inputs(batch, seq, hidden, vocab)
    ref_loss, _, ref_dgrad, ref_wgrad = _lm_head_reference(inp, weight, target, batch)

    x = inp.clone().requires_grad_()
    w = weight.clone().requires_grad_()
    loss, loss_sum, _ = lm_head_cross_entropy(x, w, target, batch_size=batch, fp8_backward=True)
    loss.backward()

    def rel_err(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    torch.testing.assert_close(loss_sum, ref_loss.sum(), rtol=1e-6, atol=0)
    assert rel_err(x.grad, ref_dgrad) < 0.05
    assert rel_err(w.grad, ref_wgrad) < 0.05
