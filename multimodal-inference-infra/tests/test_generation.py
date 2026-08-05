from dataclasses import fields
from types import SimpleNamespace

import pytest

from labs.native_generation.generate import (
    GenerationStep,
    generate_cached,
    generate_naive,
)


class _TokenVector:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values),)

    def unsqueeze(self, dimension):
        assert dimension == -1
        return _SequenceTensor([[value] for value in self.values])

    def tolist(self):
        return list(self.values)


class _SequenceTensor:
    """List-backed tensor protocol used to audit the loop without PyTorch."""

    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))
        self.device = "cpu"

    def concat(self, other, *, dim):
        assert dim == 1
        return type(self)([left + right for left, right in zip(self.rows, other.rows)])

    def new_ones(self, shape):
        return type(self)([[1] * shape[1] for _ in range(shape[0])])

    def new_tensor(self, values):
        return _PositionVector(values)

    def tolist(self):
        return [list(row) for row in self.rows]


class _PositionVector:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values),)

    def tolist(self):
        return list(self.values)


class _LastLogits:
    def __init__(self, token_ids, vocabulary_size):
        self.token_ids = list(token_ids)
        self.shape = (len(self.token_ids), vocabulary_size)

    def argmax(self, *, dim):
        assert dim == -1
        return _TokenVector(self.token_ids)


class _Logits:
    def __init__(self, batch_size, sequence_length, token_ids, vocabulary_size=16):
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.token_ids = token_ids
        self.vocabulary_size = vocabulary_size
        self.shape = (batch_size, sequence_length, vocabulary_size)

    def __getitem__(self, index):
        assert index == (slice(None), -1, slice(None))
        return _LastLogits(self.token_ids, self.vocabulary_size)


class _Cache:
    def __init__(self, sequence_length):
        self.sequence_length = sequence_length

    def get_seq_length(self):
        return self.sequence_length


class _DeterministicCausalModel:
    """Returns known tokens and a cache that grows exactly by model input length."""

    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.calls = []

    def __call__(self, **kwargs):
        input_ids = kwargs["input_ids"]
        attention_mask = kwargs["attention_mask"]
        past = kwargs.get("past_key_values")
        positions = kwargs["cache_position"].tolist()
        self.calls.append(
            {
                "input_rows": input_ids.tolist(),
                "mask_rows": attention_mask.tolist(),
                "input_length": input_ids.shape[1],
                "mask_length": attention_mask.shape[1],
                "positions": positions,
                "past_length": None if past is None else past.get_seq_length(),
                "use_cache": kwargs["use_cache"],
            }
        )
        token = self.tokens[len(self.calls) - 1]
        logits = _Logits(input_ids.shape[0], input_ids.shape[1], [token] * input_ids.shape[0])
        cache = None
        if kwargs["use_cache"]:
            previous = 0 if past is None else past.get_seq_length()
            cache = _Cache(previous + input_ids.shape[1])
        return SimpleNamespace(logits=logits, past_key_values=cache)


def _prompt(batch_size=1):
    input_ids = _SequenceTensor([[11, 12, 13] for _ in range(batch_size)])
    attention_mask = _SequenceTensor([[1, 1, 1] for _ in range(batch_size)])
    return input_ids, attention_mask


def _left_padded_prompt():
    return (
        _SequenceTensor([[11, 12, 13], [0, 21, 22]]),
        _SequenceTensor([[1, 1, 1], [0, 1, 1]]),
    )


def test_generation_step_public_fields_match_the_learning_trace():
    assert [field.name for field in fields(GenerationStep)] == [
        "token_id",
        "position",
        "logits_shape",
        "cache_length",
        "elapsed_ms",
    ]


def test_naive_loop_recomputes_full_sequence_and_updates_mask_each_step():
    """Sending only the latest token or retaining the original mask must fail."""
    model = _DeterministicCausalModel([4, 5, 2])
    input_ids, attention_mask = _prompt()

    generated, steps = generate_naive(model, input_ids, attention_mask, 8, eos_token_id=2)

    assert generated.tolist() == [[11, 12, 13, 4, 5, 2]]
    assert [call["input_length"] for call in model.calls] == [3, 4, 5]
    assert [call["mask_length"] for call in model.calls] == [3, 4, 5]
    assert [call["positions"] for call in model.calls] == [
        [0, 1, 2],
        [0, 1, 2, 3],
        [0, 1, 2, 3, 4],
    ]
    assert all(call["use_cache"] is False for call in model.calls)
    assert [step.position for step in steps] == [3, 4, 5]
    assert [step.cache_length for step in steps] == [0, 0, 0]


def test_cached_loop_prefills_full_prompt_then_sends_one_token():
    """Re-sending the full sequence during Decode defeats cache reuse."""
    model = _DeterministicCausalModel([4, 5, 2])
    input_ids, attention_mask = _prompt()

    generated, steps = generate_cached(model, input_ids, attention_mask, 8, eos_token_id=2)

    assert generated.tolist() == [[11, 12, 13, 4, 5, 2]]
    assert [call["input_length"] for call in model.calls] == [3, 1, 1]
    assert [call["mask_length"] for call in model.calls] == [3, 4, 5]
    assert [call["positions"] for call in model.calls] == [[0, 1, 2], [3], [4]]
    assert [call["past_length"] for call in model.calls] == [None, 3, 4]
    assert all(call["use_cache"] is True for call in model.calls)
    assert [step.position for step in steps] == [3, 4, 5]
    assert [step.cache_length for step in steps] == [3, 4, 5]


def test_naive_and_cached_paths_emit_identical_tokens_and_stop_at_eos():
    """Checking EOS before append would omit EOS; checking too late would over-generate."""
    naive_model = _DeterministicCausalModel([7, 2, 9])
    cached_model = _DeterministicCausalModel([7, 2, 9])
    input_ids, attention_mask = _prompt(batch_size=2)

    naive, naive_steps = generate_naive(
        naive_model, input_ids, attention_mask, 10, eos_token_id=2
    )
    cached, cached_steps = generate_cached(
        cached_model, input_ids, attention_mask, 10, eos_token_id=2
    )

    assert naive.tolist() == cached.tolist() == [
        [11, 12, 13, 7, 2],
        [11, 12, 13, 7, 2],
    ]
    assert [step.token_id for step in naive_steps] == [7, 2]
    assert [step.token_id for step in cached_steps] == [7, 2]
    assert len(naive_model.calls) == len(cached_model.calls) == 2
    assert all(step.logits_shape == (2, 16) for step in naive_steps + cached_steps)
    assert all(step.elapsed_ms >= 0.0 for step in naive_steps + cached_steps)


@pytest.mark.parametrize("function", [generate_naive, generate_cached])
def test_zero_token_budget_returns_original_state_without_forward(function):
    model = _DeterministicCausalModel([4])
    input_ids, attention_mask = _prompt()

    generated, steps = function(model, input_ids, attention_mask, 0, eos_token_id=2)

    assert generated.tolist() == input_ids.tolist()
    assert steps == []
    assert model.calls == []


@pytest.mark.parametrize("function", [generate_naive, generate_cached])
def test_generation_rejects_invalid_shapes_or_budget(function):
    model = _DeterministicCausalModel([4])
    input_ids, attention_mask = _prompt()

    with pytest.raises(ValueError, match="max_new_tokens"):
        function(model, input_ids, attention_mask, -1, eos_token_id=2)
    with pytest.raises(ValueError, match="same shape"):
        function(
            model,
            input_ids,
            _SequenceTensor([[1, 1]]),
            1,
            eos_token_id=2,
        )


@pytest.mark.parametrize("function", [generate_naive, generate_cached])
def test_left_padded_batch_keeps_last_prompt_column_valid_and_appends_contiguously(
    function,
):
    """Appending after right padding would create a discontinuous 1,0,1 mask."""
    model = _DeterministicCausalModel([7, 2])
    input_ids, attention_mask = _left_padded_prompt()

    generated, _steps = function(model, input_ids, attention_mask, 4, eos_token_id=2)

    assert generated.tolist() == [
        [11, 12, 13, 7, 2],
        [0, 21, 22, 7, 2],
    ]
    assert model.calls[0]["input_rows"] == [[11, 12, 13], [0, 21, 22]]
    assert model.calls[0]["mask_rows"] == [[1, 1, 1], [0, 1, 1]]
    assert model.calls[1]["mask_rows"] == [[1, 1, 1, 1], [0, 1, 1, 1]]
    assert all(row[-1] == 1 for row in model.calls[0]["mask_rows"])


@pytest.mark.parametrize("function", [generate_naive, generate_cached])
def test_generation_rejects_right_padding_that_would_select_padding_logits(function):
    model = _DeterministicCausalModel([7])
    input_ids = _SequenceTensor([[11, 12, 0], [21, 22, 23]])
    right_padded_mask = _SequenceTensor([[1, 1, 0], [1, 1, 1]])

    with pytest.raises(ValueError, match="only unpadded or left-padded"):
        function(model, input_ids, right_padded_mask, 1, eos_token_id=2)
