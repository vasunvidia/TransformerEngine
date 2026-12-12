# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import random
import pytest
import torch
from transformer_engine.pytorch import lm_head_cross_entropy, parallel_cross_entropy
from transformer_engine.pytorch.triton.lm_head_fp8_backward import (
    cross_entropy_fp8_grad,
    lm_head_fp8_backward,
)

from utils import dtype_tols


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
    """Reject inputs that violate dtype, shape, device, or overwrite assumptions."""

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


def test_parallel_cross_entropy_deprecated_input_alias():
    """The deprecated _input keyword remains compatible with the replaced path."""

    logits = torch.randn(2, 3, 5, device="cuda")
    target = torch.zeros((2, 3), dtype=torch.int64, device="cuda")
    with pytest.warns(FutureWarning, match="_input"):
        alias_loss = parallel_cross_entropy(logits, target, _input=logits)
    direct_loss = parallel_cross_entropy(logits, target)
    torch.testing.assert_close(alias_loss, direct_loss)


def _logits_with_argmax_cases(shape, dtype):
    """BF16-representable logits whose rows exercise ties within and across 32K-wide blocks."""

    torch.manual_seed(7)
    values = torch.randn(shape, dtype=torch.bfloat16, device="cuda").to(dtype)
    vocab = shape[-1]
    peak = 8.0
    values[0, 0, [5, vocab - 30000]] = peak  # equal maxima in different blocks
    values[0, 1, [vocab - 30000, vocab - 4]] = peak  # equal maxima in later blocks
    values[0, 2, [100, 7]] = peak  # equal maxima in the same block
    values[0, 3, vocab - 1] = peak  # a strictly larger maximum in the last block
    values[0, 4] = 0.5  # a constant row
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
    loss, loss_sum, _ = lm_head_cross_entropy(
        x, w, target, batch_size=batch, fp8_backward=True
    )
    loss.backward()

    def rel_err(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    torch.testing.assert_close(loss_sum, ref_loss.sum(), rtol=1e-6, atol=0)
    assert rel_err(x.grad, ref_dgrad) < 0.05
    assert rel_err(w.grad, ref_wgrad) < 0.05
