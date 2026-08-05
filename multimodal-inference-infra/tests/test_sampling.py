import math
import random

import pytest

from labs.native_generation.sampling import (
    _sample_token_rows,
    _sampling_probabilities,
    greedy_token,
    sample_token,
)


class _ArgmaxTensor:
    """Small real-behavior substitute for Tensor.argmax when Torch is absent."""

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def argmax(self, *, dim):
        assert dim == -1
        return [max(range(len(row)), key=row.__getitem__) for row in self.rows]


def test_greedy_token_selects_each_rows_largest_logit():
    """Selecting the first row globally instead of per batch must fail."""
    logits = _ArgmaxTensor([[0.1, 2.0, 1.0], [3.0, 1.0, 4.0]])

    assert greedy_token(logits) == [1, 2]


@pytest.mark.parametrize("temperature", [0.0, -1.0, math.inf, math.nan])
def test_sampling_rejects_nonpositive_or_nonfinite_temperature(temperature):
    """Invalid temperature must fail before probability normalization."""
    with pytest.raises(ValueError, match="temperature must be finite and positive"):
        _sampling_probabilities([[1.0, 2.0]], temperature, None, None)


def test_temperature_changes_distribution_without_changing_ranking():
    """Omitting temperature division would make these probabilities equal."""
    cold = _sampling_probabilities([[0.0, 1.0]], 0.5, None, None)[0]
    hot = _sampling_probabilities([[0.0, 1.0]], 2.0, None, None)[0]

    assert cold[1] > hot[1] > hot[0] > cold[0]


def test_top_k_masks_every_token_outside_largest_k():
    """A wrong threshold or ascending sort would leave the wrong IDs sampleable."""
    probabilities = _sampling_probabilities([[1.0, 4.0, 3.0, 2.0]], 1.0, 2, None)[0]

    assert probabilities[0] == 0.0
    assert probabilities[3] == 0.0
    assert probabilities[1] > probabilities[2] > 0.0
    assert sum(probabilities) == pytest.approx(1.0)


def test_top_k_retains_tokens_tied_at_kth_value_threshold():
    """The reference path must match Torch's kth-value threshold on ties."""
    probabilities = _sampling_probabilities([[2.0, 2.0, 1.0]], 1.0, 1, None)[0]

    assert probabilities == pytest.approx([0.5, 0.5, 0.0])


def test_top_p_keeps_crossing_token_and_masks_later_tokens():
    """Masking the crossing token itself can produce an empty nucleus."""
    probabilities = _sampling_probabilities([[4.0, 3.0, 2.0, 1.0]], 1.0, None, 0.8)[0]

    assert probabilities[0] > probabilities[1] > 0.0
    assert probabilities[2:] == [0.0, 0.0]
    assert sum(probabilities) == pytest.approx(1.0)


def test_top_p_exact_equality_keeps_smallest_reaching_set_and_renormalizes():
    """Using a strict greater-than boundary would retain the second tied token."""
    probabilities = _sampling_probabilities([[0.0, 0.0]], 1.0, None, 0.5)[0]

    assert probabilities == [1.0, 0.0]
    assert sum(probabilities) == pytest.approx(1.0)


def test_fixed_generator_reproduces_sample_sequence():
    """Using module-global randomness would make identical generators diverge."""
    rows = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    first = random.Random(7)
    second = random.Random(7)

    observed_a = [_sample_token_rows(rows, 1.0, None, None, first) for _ in range(5)]
    observed_b = [_sample_token_rows(rows, 1.0, None, None, second) for _ in range(5)]

    assert observed_a == observed_b


def test_sampling_preserves_batch_shape():
    """Flattening batch and vocabulary axes would return one token total."""
    selected = _sample_token_rows(
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        temperature=1.0,
        top_k=1,
        top_p=None,
        generator=random.Random(3),
    )

    assert selected == [0, 1]


@pytest.mark.parametrize(
    ("top_k", "top_p", "message"),
    [
        (0, None, "top_k must be positive"),
        (None, 0.0, "top_p must be in"),
        (None, 1.1, "top_p must be in"),
    ],
)
def test_sampling_rejects_invalid_filter_parameters(top_k, top_p, message):
    with pytest.raises(ValueError, match=message):
        _sampling_probabilities([[1.0, 2.0]], 1.0, top_k, top_p)


@pytest.fixture
def torch_module():
    """Skip only real-Torch contracts; dependency-free tests still execute."""
    return pytest.importorskip("torch")


def test_public_sample_token_reproduces_with_fixed_torch_generator(torch_module):
    logits = torch_module.zeros((4, 3), dtype=torch_module.float32)
    first = torch_module.Generator(device="cpu").manual_seed(17)
    second = torch_module.Generator(device="cpu").manual_seed(17)

    selected_a = sample_token(logits, 1.0, None, None, first)
    selected_b = sample_token(logits, 1.0, None, None, second)

    assert torch_module.equal(selected_a, selected_b)
    assert selected_a.shape == (4,)


def test_public_sample_token_preserves_higher_leading_dimensions(torch_module):
    logits = torch_module.zeros((2, 3, 5), dtype=torch_module.float32)
    generator = torch_module.Generator(device="cpu").manual_seed(9)

    selected = sample_token(logits, 1.0, None, None, generator)

    assert selected.shape == (2, 3)


def test_public_sample_token_top_k_retains_kth_threshold_ties(torch_module):
    logits = torch_module.tensor([[2.0, 2.0, -100.0]]).expand(256, -1)
    generator = torch_module.Generator(device="cpu").manual_seed(5)

    selected = sample_token(logits, 1.0, 1, None, generator)

    assert set(selected.tolist()) == {0, 1}


def test_public_sample_token_top_p_equality_keeps_only_first_token(torch_module):
    logits = torch_module.zeros((64, 2), dtype=torch_module.float32)
    generator = torch_module.Generator(device="cpu").manual_seed(11)

    selected = sample_token(logits, 1.0, None, 0.5, generator)

    assert selected.tolist() == [0] * 64


@pytest.mark.parametrize(
    ("temperature", "top_k", "top_p", "message"),
    [
        (0.0, None, None, "temperature must be finite and positive"),
        (1.0, 0, None, "top_k must be positive"),
        (1.0, None, 0.0, "top_p must be in"),
    ],
)
def test_public_sample_token_rejects_invalid_parameters(
    torch_module, temperature, top_k, top_p, message
):
    logits = torch_module.zeros((2, 3), dtype=torch_module.float32)
    generator = torch_module.Generator(device="cpu").manual_seed(1)

    with pytest.raises(ValueError, match=message):
        sample_token(logits, temperature, top_k, top_p, generator)
