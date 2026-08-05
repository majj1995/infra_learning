from types import SimpleNamespace
from pathlib import Path

import pytest

from labs.native_generation.generate import generate_cached_result
from labs.native_generation.qwen2_5_vl import Qwen25VLCachedAdapter
from labs.native_generation.run_canonical_qwen import (
    run_canonical_generation,
    validate_generation_trace,
)
from labs.common.canonical_request import load_canonical_request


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

    def reshape(self, first, second, third):
        assert (first, second, third) == (1, 1, -1)
        return _PositionGrid([[self.values]])

    def tolist(self):
        return list(self.values)


class _PositionGrid:
    def __init__(self, axes):
        self.axes = [[list(row) for row in axis] for axis in axes]
        self.shape = (len(self.axes), len(self.axes[0]), len(self.axes[0][0]))

    @classmethod
    def prefill(cls, length):
        return cls([[[*range(length)]]] * 3)

    def expand(self, axes, batch, final):
        assert self.shape[0] == 1 and axes == 3 and batch == 1 and final == -1
        return type(self)([self.axes[0], self.axes[0], self.axes[0]])

    def __add__(self, delta):
        value = delta.value
        return type(self)(
            [[[position + value for position in row] for row in axis] for axis in self.axes]
        )

    def tolist(self):
        return self.axes


class _RopeDelta:
    shape = (1, 1)

    def __init__(self, value):
        self.value = value

    def reshape(self, first, second, third):
        assert (first, second, third) == (1, 1, 1)
        return self

    def tolist(self):
        return [[self.value]]


class _LastLogits:
    def __init__(self, token_id):
        self.token_id = token_id
        self.shape = (1, 16)

    def argmax(self, *, dim):
        assert dim == -1
        return _TokenVector([self.token_id])


class _Logits:
    shape = (1, 1, 16)

    def __init__(self, token_id):
        self.token_id = token_id

    def __getitem__(self, index):
        assert index == (slice(None), -1, slice(None))
        return _LastLogits(self.token_id)


class _Cache:
    def __init__(self, sequence_length):
        self.sequence_length = sequence_length

    def get_seq_length(self):
        return self.sequence_length


class _QwenCore:
    def get_rope_index(self, input_ids, **kwargs):
        required = {"attention_mask", "image_grid_thw", "mm_token_type_ids"}
        assert required <= kwargs.keys()
        return _PositionGrid.prefill(input_ids.shape[1]), _RopeDelta(20)


class _StrictQwen25Model:
    """Behavioral fake: invalid multimodal/cache boundaries abort generation."""

    def __init__(self, tokens=(7, 2), *, advance_cache=True):
        self.model = _QwenCore()
        self.config = SimpleNamespace(model_type="qwen2_5_vl")
        self.tokens = list(tokens)
        self.advance_cache = advance_cache
        self.step = 0

    def __call__(self, **kwargs):
        past = kwargs["past_key_values"]
        input_ids = kwargs["input_ids"]
        position_ids = kwargs["position_ids"]
        if past is None:
            for name in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
                if name not in kwargs:
                    raise AssertionError(f"Prefill lost {name}")
            assert input_ids.shape == (1, 4)
            assert position_ids.tolist() == [
                [[0, 1, 2, 3]],
                [[0, 1, 2, 3]],
                [[0, 1, 2, 3]],
            ]
            previous_length = 0
        else:
            leaked = {
                "pixel_values",
                "image_grid_thw",
                "mm_token_type_ids",
                "pixel_values_videos",
                "video_grid_thw",
                "second_per_grid_ts",
            } & kwargs.keys()
            if leaked:
                raise AssertionError(f"visual kwargs leaked into Decode: {sorted(leaked)}")
            if input_ids.shape != (1, 1):
                raise AssertionError("Decode must receive exactly one new token")
            previous_length = past.get_seq_length()
            expected_position = previous_length + 20
            assert position_ids.tolist() == [
                [[expected_position]],
                [[expected_position]],
                [[expected_position]],
            ]

        next_length = previous_length + input_ids.shape[1] if self.advance_cache else previous_length
        output = SimpleNamespace(
            logits=_Logits(self.tokens[self.step]),
            past_key_values=_Cache(next_length),
            rope_deltas=_RopeDelta(20),
        )
        self.step += 1
        return output


def _processor_inputs():
    return {
        "input_ids": _SequenceTensor([[11, 12, 13, 14]]),
        "attention_mask": _SequenceTensor([[1, 1, 1, 1]]),
        "pixel_values": SimpleNamespace(shape=(12, 1176)),
        "image_grid_thw": SimpleNamespace(shape=(1, 3), tolist=lambda: [[1, 4, 6]]),
        "mm_token_type_ids": _SequenceTensor([[0, 1, 1, 0]]),
    }


def test_qwen25_adapter_runs_prefill_only_vision_and_single_token_decode():
    """Leaking vision, re-sending history, or not advancing MRoPE must fail."""
    model = _StrictQwen25Model()
    inputs = _processor_inputs()
    adapter = Qwen25VLCachedAdapter(model, inputs)

    result = generate_cached_result(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        max_new_tokens=8,
        eos_token_id=2,
        adapter=adapter,
    )

    assert result.sequence.tolist() == [[11, 12, 13, 14, 7, 2]]
    assert result.generated_token_ids == (7, 2)
    assert result.stop_reason == "eos"
    assert [step.phase for step in result.steps] == ["prefill", "decode"]
    assert [step.input_shape for step in result.steps] == [(1, 4), (1, 1)]
    assert [step.cache_length_before for step in result.steps] == [0, 4]
    assert [step.cache_length_after for step in result.steps] == [4, 5]
    assert [step.position_ids_shape for step in result.steps] == [(3, 1, 4), (3, 1, 1)]


def test_cached_loop_rejects_a_qwen_cache_that_does_not_advance():
    """Silently reusing a stale cache would also reuse the wrong Decode position."""
    model = _StrictQwen25Model(tokens=(7,), advance_cache=False)
    inputs = _processor_inputs()

    with pytest.raises(RuntimeError, match="cache length did not advance"):
        generate_cached_result(
            model,
            inputs["input_ids"],
            inputs["attention_mask"],
            max_new_tokens=1,
            eos_token_id=2,
            adapter=Qwen25VLCachedAdapter(model, inputs),
        )


def test_cached_result_records_budget_stop_reason_when_eos_is_not_seen():
    """Returning no explicit stop reason makes a persisted run ambiguous."""
    model = _StrictQwen25Model(tokens=(7,))
    inputs = _processor_inputs()

    result = generate_cached_result(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        max_new_tokens=1,
        eos_token_id=2,
        adapter=Qwen25VLCachedAdapter(model, inputs),
    )

    assert result.generated_token_ids == (7,)
    assert result.stop_reason == "max_new_tokens"


def test_cached_result_accepts_multiple_model_eos_token_ids():
    model = _StrictQwen25Model(tokens=(3,))
    inputs = _processor_inputs()

    result = generate_cached_result(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        max_new_tokens=2,
        eos_token_id=(2, 3),
        adapter=Qwen25VLCachedAdapter(model, inputs),
    )

    assert result.generated_token_ids == (3,)
    assert result.stop_reason == "eos"


class _FakeCanonicalProcessor:
    def __init__(self):
        self.inputs = _processor_inputs()

    def apply_chat_template(self, messages, **kwargs):
        image_item, text_item = messages[0]["content"]
        assert messages[0]["role"] == "user"
        assert image_item["type"] == "image"
        assert Path(image_item["path"]).suffix == ".png"
        assert text_item["type"] == "text"
        assert kwargs == {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        return self.inputs

    def batch_decode(self, token_batches, **kwargs):
        assert token_batches == [[7, 2]]
        assert kwargs == {
            "skip_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        }
        return ["red circle; VLM-7"]


def test_canonical_runner_persists_actual_grid_asset_steps_and_final_result():
    """Dropping grid/hash/step state/final text/stop reason must fail."""
    repository_root = Path(__file__).resolve().parents[1]
    request = load_canonical_request(repository_root)

    trace = run_canonical_generation(
        model=_StrictQwen25Model(),
        processor=_FakeCanonicalProcessor(),
        request=request,
        eos_token_id=2,
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        model_revision="test-revision",
        validation_status="Syntax/Logic Checked",
    )

    assert trace["request"]["image"] == {
        "identity": "assets/samples/canonical-vlm-scene.png",
        "media_type": "image/png",
        "sha256": request.image_sha256,
        "size_bytes": request.image_path.stat().st_size,
    }
    assert trace["processor"]["image_grid_thw"] == {
        "shape": [1, 3],
        "values": [[1, 4, 6]],
    }
    assert trace["generation"]["generated_token_ids"] == [7, 2]
    assert trace["generation"]["text"] == "red circle; VLM-7"
    assert trace["generation"]["stop_reason"] == "eos"
    assert [step["phase"] for step in trace["generation"]["steps"]] == [
        "prefill",
        "decode",
    ]
    assert trace["generation"]["steps"][1]["input_shape"] == [1, 1]
    assert trace["generation"]["steps"][1]["cache_length_before"] == 4
    assert trace["generation"]["steps"][1]["cache_length_after"] == 5
    assert validate_generation_trace(trace) == []


def test_generation_trace_validator_rejects_missing_stop_reason():
    repository_root = Path(__file__).resolve().parents[1]
    trace = run_canonical_generation(
        model=_StrictQwen25Model(),
        processor=_FakeCanonicalProcessor(),
        request=load_canonical_request(repository_root),
        eos_token_id=2,
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        model_revision="test-revision",
        validation_status="Syntax/Logic Checked",
    )
    del trace["generation"]["stop_reason"]

    assert validate_generation_trace(trace) == ["generation.stop_reason is missing"]
