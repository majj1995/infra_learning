import math
import random

import pytest

from labs.native_generation.sampling import (
    _sample_token_rows,
    _sampling_probabilities,
    greedy_token,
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
