import json
import builtins
from types import SimpleNamespace

from labs.model_trace import trace_qwen_vl


class _Scalar:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def item(self):
        return self.value


class _FiniteMask:
    def __init__(self, values):
        self.values = values

    def logical_not(self):
        return _FiniteMask([not value for value in self.values])

    def sum(self):
        return _Scalar(sum(self.values))


class _Tensor:
    def __init__(self, values, shape):
        self.values = list(values)
        self.shape = shape
        self.dtype = "float32"
        self.device = "cpu"

    def detach(self):
        return self

    def cpu(self):
        return self

    def flatten(self):
        return self

    def __getitem__(self, index):
        values = self.values[index]
        if not isinstance(values, list):
            values = [values]
        return _Tensor(values, (len(values),))

    def tolist(self):
        return self.values

    def numel(self):
        return len(self.values)

    def min(self):
        return _Scalar(min(self.values))

    def max(self):
        return _Scalar(max(self.values))

    def mean(self):
        return _Scalar(sum(self.values) / len(self.values))

    def isfinite(self):
        return _FiniteMask([True] * len(self.values))


class _Handle:
    def __init__(self):
        self.removed = False

    def remove(self):
        self.removed = True


class _Module:
    def __init__(self):
        self.hooks = []
        self.handles = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        handle = _Handle()
        self.handles.append(handle)
        return handle

    def emit(self, inputs, output):
        for hook in self.hooks:
            hook(self, inputs, output)


class _Model:
    def __init__(self):
        self.call_kwargs = None
        self.modules = {
            "model.visual.merger": _Module(),
            "model.language_model.layers.0": _Module(),
            "model.language_model.layers.2": _Module(),
        }

    def named_modules(self):
        return self.modules.items()

    def __call__(self, **kwargs):
        self.call_kwargs = kwargs
        hidden = _Tensor([1.0], (1, 4, 8))
        self.modules["model.visual.merger"].emit((hidden,), _Tensor([1.0], (1, 8)))
        self.modules["model.language_model.layers.0"].emit((hidden,), hidden)
        self.modules["model.language_model.layers.2"].emit((hidden,), hidden)
        return SimpleNamespace(logits=_Tensor([1.0], (1, 1, 16)))


class _InferenceMode:
    def __enter__(self):
        return None

    def __exit__(self, _type, _value, _traceback):
        return False


class _Torch:
    @staticmethod
    def inference_mode():
        return _InferenceMode()


def _snapshot(name, shape):
    return {
        "name": name,
        "shape": list(shape),
        "dtype": "float32",
        "device": "cpu",
        "minimum": 0.0,
        "maximum": 1.0,
        "mean": 0.5,
        "sample": [0.0],
        "non_finite_count": 0,
    }


def _complete_pinned_trace():
    layer_name = "model.language_model.layers.0"
    trace = trace_qwen_vl.new_trace_document(
        trace_qwen_vl.PINNED_MODEL_ID,
        trace_qwen_vl.PINNED_MODEL_REVISION,
    )
    trace["execution"].update({"status": "Succeeded", "stage": "complete"})
    trace["software"]["transformers"] = trace_qwen_vl.PINNED_TRANSFORMERS_VERSION
    trace["model"].update(
        {
            "resolved_commit": trace_qwen_vl.PINNED_MODEL_REVISION,
            "model_type": "qwen2_5_vl",
            "class": "Qwen2_5_VLForConditionalGeneration",
            "vocab_size": 16,
            "hidden_size": 8,
        }
    )
    trace["processor_outputs"] = {
        "input_ids": _snapshot("processor.input_ids", (1, 4)),
        "attention_mask": _snapshot("processor.attention_mask", (1, 4)),
        "pixel_values": _snapshot("processor.pixel_values", (4, 3)),
        "image_grid_thw": _snapshot("processor.image_grid_thw", (1, 3)),
        "mm_token_type_ids": _snapshot("processor.mm_token_type_ids", (1, 4)),
    }
    trace["vision_grid_metadata"] = {
        "image_grid_thw": {"shape": [1, 3], "values": [[1, 2, 2]]}
    }
    trace["merged_vision_features"] = _snapshot("model.visual.merger", (1, 8))
    trace["fused_input_sequence"] = _snapshot(f"{layer_name}.input", (1, 4, 8))
    trace["decoder_layers"] = {
        layer_name: {
            "module_name": layer_name,
            "input": trace["fused_input_sequence"],
            "output": _snapshot(f"{layer_name}.output", (1, 4, 8)),
        }
    }
    trace["final_logits"] = {
        "logical_full_shape": [1, 4, 16],
        "materialized_shape": [1, 1, 16],
        "last_position": _snapshot("final_logits.last_position", (1, 16)),
    }
    trace["selected_next_token"] = {"ids": [3], "text": ["x"], "policy": "greedy_argmax"}
    trace["validation"]["checks"] = [
        {"name": "image_placeholders_equal_merged_tokens", "passed": True},
        {"name": "merger_output_equal_merged_tokens", "passed": True},
    ]
    return trace, [layer_name]


def test_forward_materializes_only_last_position_logits_and_removes_hooks():
    model = _Model()
    trace = trace_qwen_vl.new_trace_document("model", "revision")

    outputs = trace_qwen_vl._run_model_forward(
        _Torch(), model, {"input_ids": object()}, [0, 2], trace, max_values=1
    )

    assert outputs.logits.shape == (1, 1, 16)
    assert model.call_kwargs["logits_to_keep"] == 1
    assert all(handle.removed for module in model.modules.values() for handle in module.handles)


def test_layer_zero_uses_one_hook_and_reuses_its_input_snapshot():
    model = _Model()
    trace = trace_qwen_vl.new_trace_document("model", "revision")

    handles = trace_qwen_vl._register_trace_hooks(model, [0], trace, max_values=1)
    hidden = _Tensor([1.0], (1, 4, 8))
    model.modules["model.language_model.layers.0"].emit((hidden,), hidden)

    assert len(model.modules["model.language_model.layers.0"].hooks) == 1
    assert trace["decoder_layers"]["model.language_model.layers.0"]["input"] is trace[
        "fused_input_sequence"
    ]
    trace_qwen_vl._remove_hooks(handles)


def test_complete_pinned_trace_is_verified():
    trace, selected_layers = _complete_pinned_trace()

    trace_qwen_vl.finalize_trace_validation(trace, selected_layers)

    assert trace["validation"]["status"] == "Verified"
    assert trace["validation"]["checks"]
    assert all(check["passed"] for check in trace["validation"]["checks"])


def test_version_mismatch_cannot_be_verified():
    trace, selected_layers = _complete_pinned_trace()
    trace["software"]["transformers"] = "5.10.0"
    trace["model"]["resolved_commit"] = "different"

    trace_qwen_vl.finalize_trace_validation(trace, selected_layers)

    checks = {check["name"]: check for check in trace["validation"]["checks"]}
    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert checks["pinned_transformers_version"]["passed"] is False
    assert checks["resolved_model_revision"]["passed"] is False


def test_missing_observation_or_wrong_shape_cannot_be_verified():
    trace, selected_layers = _complete_pinned_trace()
    trace["fused_input_sequence"] = None
    trace["final_logits"]["materialized_shape"] = [1, 4, 16]

    trace_qwen_vl.finalize_trace_validation(trace, selected_layers)

    checks = {check["name"]: check for check in trace["validation"]["checks"]}
    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert checks["fused_input_sequence_present"]["passed"] is False
    assert checks["materialized_last_logits_shape"]["passed"] is False


def test_missing_runtime_shape_checks_cannot_be_verified():
    trace, selected_layers = _complete_pinned_trace()
    trace["validation"]["checks"] = []

    trace_qwen_vl.finalize_trace_validation(trace, selected_layers)

    checks = {check["name"]: check for check in trace["validation"]["checks"]}
    assert trace["validation"]["status"] == "Syntax/Logic Checked"
    assert checks["runtime_shape_checks_complete"]["passed"] is False


def test_trace_document_remains_json_safe_after_validation():
    trace, selected_layers = _complete_pinned_trace()

    trace_qwen_vl.finalize_trace_validation(trace, selected_layers)

    json.dumps(trace, allow_nan=False)


def _main_args(tmp_path, *, model=None, prompt="DO NOT PERSIST THIS PROMPT"):
    return [
        "--model",
        model or trace_qwen_vl.PINNED_MODEL_ID,
        "--revision",
        trace_qwen_vl.PINNED_MODEL_REVISION,
        "--image",
        str(tmp_path / "private-image.png"),
        "--prompt",
        prompt,
        "--output",
        str(tmp_path / "trace.json"),
    ]


def test_import_failure_writes_redacted_trace_and_returns_nonzero(tmp_path, monkeypatch):
    original_import = builtins.__import__

    def fail_torch_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("SECRET_IMPORT_DETAIL")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_torch_import)
    local_model = str(tmp_path / "private-model")

    return_code = trace_qwen_vl.main(_main_args(tmp_path, model=local_model))

    persisted = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    rendered = json.dumps(persisted)
    assert return_code == 1
    assert persisted["execution"]["status"] == "Failed"
    assert persisted["execution"]["stage"] == "dependency_import"
    assert persisted["validation"]["status"] == "Hardware Required"
    assert persisted["model"]["id"] == "<local-checkpoint>"
    assert "SECRET_IMPORT_DETAIL" not in rendered
    assert "DO NOT PERSIST THIS PROMPT" not in rendered
    assert str(tmp_path) not in rendered


def test_forward_failure_writes_stage_and_safe_error_without_prompt(tmp_path, monkeypatch):
    def fail_forward(_args, trace=None):
        trace["software"].update({"torch": "2.x", "transformers": "5.9.0"})
        trace["execution"].update({"status": "Running", "stage": "model_forward"})
        raise RuntimeError("SECRET_FORWARD_DETAIL /private/input.png")

    monkeypatch.setattr(trace_qwen_vl, "run_trace", fail_forward)

    return_code = trace_qwen_vl.main(_main_args(tmp_path))

    persisted = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    rendered = json.dumps(persisted)
    assert return_code == 1
    assert persisted["execution"]["status"] == "Failed"
    assert persisted["execution"]["stage"] == "model_forward"
    assert persisted["execution"]["error"]["type"] == "RuntimeError"
    assert "SECRET_FORWARD_DETAIL" not in rendered
    assert "/private/input.png" not in rendered
    assert "DO NOT PERSIST THIS PROMPT" not in rendered


def test_final_write_failure_is_recorded_and_retried_atomically(tmp_path, monkeypatch):
    def successful_run(_args, trace=None):
        trace["execution"].update({"status": "Succeeded", "stage": "complete"})
        trace["validation"]["status"] = "Syntax/Logic Checked"
        return trace

    original_write_trace = trace_qwen_vl.write_trace
    calls = []

    def fail_second_write(trace, output_path):
        calls.append(trace["execution"]["stage"])
        if len(calls) == 2:
            raise OSError("SECRET_WRITE_DETAIL")
        return original_write_trace(trace, output_path)

    monkeypatch.setattr(trace_qwen_vl, "run_trace", successful_run)
    monkeypatch.setattr(trace_qwen_vl, "write_trace", fail_second_write)

    return_code = trace_qwen_vl.main(_main_args(tmp_path))

    persisted = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    rendered = json.dumps(persisted)
    assert return_code == 1
    assert len(calls) == 3
    assert persisted["execution"]["status"] == "Failed"
    assert persisted["execution"]["stage"] == "write_trace"
    assert persisted["execution"]["error"]["type"] == "OSError"
    assert "SECRET_WRITE_DETAIL" not in rendered
