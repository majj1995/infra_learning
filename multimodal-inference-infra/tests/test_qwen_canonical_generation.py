import hashlib
import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path

import pytest

from labs.native_generation.generate import generate_cached_result
from labs.native_generation.qwen2_5_vl import Qwen25VLCachedAdapter
from labs.native_generation.run_canonical_qwen import (
    _load_and_run,
    run_canonical_generation,
    validate_generation_trace,
)
from labs.common.canonical_request import CanonicalRequest, load_canonical_request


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
    def __init__(self, resolved_commit=None):
        self.inputs = _processor_inputs()
        if resolved_commit is not None:
            self._commit_hash = resolved_commit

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
        transformers_version="test-version",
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
        transformers_version="test-version",
    )
    del trace["generation"]["stop_reason"]

    assert validate_generation_trace(trace) == ["generation.stop_reason is missing"]


def _install_fake_runtime(
    monkeypatch,
    *,
    transformers_version="5.9.0",
    model_commit="cc594898137f460bfe9f0759e9844b3ce807cfb5",
    processor_commit="cc594898137f460bfe9f0759e9844b3ce807cfb5",
    model_type="qwen2_5_vl",
    model_class_name="Qwen2_5_VLForConditionalGeneration",
):
    class _TorchModule(ModuleType):
        __version__ = "2.test"

        @staticmethod
        def manual_seed(seed):
            assert seed == 7

    class _AutoProcessor:
        @classmethod
        def from_pretrained(cls, model_id, *, revision):
            assert isinstance(model_id, str)
            assert isinstance(revision, str)
            return _FakeCanonicalProcessor(processor_commit)

    def model_init(self):
        _StrictQwen25Model.__init__(self)
        self.config.model_type = model_type
        self.config._commit_hash = model_commit
        self.generation_config = SimpleNamespace(eos_token_id=2)

    def from_pretrained(cls, model_id, **kwargs):
        assert isinstance(model_id, str)
        assert isinstance(kwargs["revision"], str)
        return cls()

    def eval_model(self):
        return self

    def move_model(self, device):
        return self

    model_class = type(
        model_class_name,
        (_StrictQwen25Model,),
        {
            "__init__": model_init,
            "from_pretrained": classmethod(from_pretrained),
            "eval": eval_model,
            "to": move_model,
        },
    )
    torch_module = _TorchModule("torch")
    torch_module.Tensor = type("FakeTorchTensor", (), {})
    transformers_module = ModuleType("transformers")
    transformers_module.__version__ = transformers_version
    transformers_module.AutoProcessor = _AutoProcessor
    transformers_module.Qwen2_5_VLForConditionalGeneration = model_class
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)


def _canonical_args(repository_root, **overrides):
    values = {
        "root": repository_root,
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "device": "auto",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _checks(trace):
    return trace["validation"]["baseline_checks"]


def test_load_and_run_verifies_only_the_fully_resolved_pinned_baseline(monkeypatch):
    repository_root = Path(__file__).resolve().parents[1]
    _install_fake_runtime(monkeypatch)

    trace = _load_and_run(_canonical_args(repository_root))

    assert trace["validation"]["status"] == "Verified"
    assert trace["model"]["resolved_commit"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert trace["processor"]["resolved_commit"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert set(_checks(trace)) == {
        "model_id",
        "requested_revision",
        "resolved_model_commit",
        "resolved_processor_commit",
        "transformers_version",
        "model_type",
        "model_class",
        "image_sha256",
    }
    assert all(check["availability"] is True for check in _checks(trace).values())
    assert all(check["matched"] is True for check in _checks(trace).values())
    assert validate_generation_trace(trace) == []


@pytest.mark.parametrize(
    ("override", "check_name"),
    [
        ({"model": "Example/experimental-model"}, "model_id"),
        ({"revision": "experimental-revision"}, "requested_revision"),
    ],
)
def test_load_and_run_downgrades_noncanonical_cli_overrides(
    monkeypatch, override, check_name
):
    repository_root = Path(__file__).resolve().parents[1]
    _install_fake_runtime(monkeypatch)

    trace = _load_and_run(_canonical_args(repository_root, **override))

    assert trace["execution"]["status"] == "Succeeded"
    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert _checks(trace)[check_name]["matched"] is False


def test_load_and_run_downgrades_a_resolved_model_commit_mismatch(monkeypatch):
    repository_root = Path(__file__).resolve().parents[1]
    _install_fake_runtime(monkeypatch, model_commit="different-model-commit")

    trace = _load_and_run(_canonical_args(repository_root))

    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert _checks(trace)["resolved_model_commit"] == {
        "expected": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "observed": "different-model-commit",
        "matched": False,
        "availability": True,
    }


@pytest.mark.parametrize("processor_commit", [None, "different-processor-commit"])
def test_load_and_run_downgrades_missing_or_mismatched_processor_commit(
    monkeypatch, processor_commit
):
    repository_root = Path(__file__).resolve().parents[1]
    _install_fake_runtime(monkeypatch, processor_commit=processor_commit)

    trace = _load_and_run(_canonical_args(repository_root))

    check = _checks(trace)["resolved_processor_commit"]
    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert check["observed"] == processor_commit
    assert check["availability"] is (processor_commit is not None)
    assert check["matched"] is False


def test_load_and_run_downgrades_a_successful_noncanonical_asset(
    monkeypatch, tmp_path
):
    from labs.native_generation import run_canonical_qwen

    _install_fake_runtime(monkeypatch)
    image_path = tmp_path / "experimental.png"
    image_path.write_bytes(b"experimental-raster")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    request = CanonicalRequest(
        image_path=image_path,
        image_identity="assets/samples/canonical-vlm-scene.png",
        image_media_type="image/png",
        image_sha256=digest,
        prompt="Describe the scene deterministically: list the count, color, and shape of each geometric object, then read the printed label exactly.",
        seed=7,
        max_new_tokens=32,
    )
    monkeypatch.setattr(run_canonical_qwen, "load_canonical_request", lambda _root: request)

    trace = _load_and_run(_canonical_args(tmp_path))

    assert trace["execution"]["status"] == "Succeeded"
    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert _checks(trace)["image_sha256"]["observed"] == digest
    assert _checks(trace)["image_sha256"]["matched"] is False


def test_load_and_run_downgrades_a_transformers_version_mismatch(monkeypatch):
    repository_root = Path(__file__).resolve().parents[1]
    _install_fake_runtime(monkeypatch, transformers_version="5.10.0")

    trace = _load_and_run(_canonical_args(repository_root))

    assert trace["execution"]["status"] == "Succeeded"
    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert _checks(trace)["transformers_version"]["matched"] is False


@pytest.mark.parametrize(
    ("field", "value", "check_name"),
    [
        ("model_type", "other_vl", "model_type"),
        ("class", "AlternateQwenClass", "model_class"),
    ],
)
def test_trace_validator_rejects_forged_verified_model_boundaries(
    monkeypatch, field, value, check_name
):
    repository_root = Path(__file__).resolve().parents[1]
    _install_fake_runtime(monkeypatch)
    trace = _load_and_run(_canonical_args(repository_root))
    trace["model"][field] = value
    trace["validation"]["status"] = "Verified"

    errors = validate_generation_trace(trace)

    assert any(check_name in error for error in errors)
    assert any("validation.status" in error for error in errors)


def test_trace_validator_rejects_caller_forged_verified_status():
    repository_root = Path(__file__).resolve().parents[1]

    trace = run_canonical_generation(
        model=_StrictQwen25Model(),
        processor=_FakeCanonicalProcessor(),
        request=load_canonical_request(repository_root),
        eos_token_id=2,
        model_id="Example/experimental-model",
        model_revision="experimental-revision",
        transformers_version="5.10.0",
    )
    trace["validation"]["status"] = "Verified"

    errors = validate_generation_trace(trace)

    assert any("validation.status" in error for error in errors)
