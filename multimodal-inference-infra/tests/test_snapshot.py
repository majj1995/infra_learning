import json

import pytest

from labs.model_trace import snapshot as snapshot_module
from labs.model_trace import trace_qwen_vl


class _Scalar:
    def __init__(self, value: float):
        self.value = value

    def item(self) -> float:
        return self.value


class TinyCpuTensor:
    """Dependency-free stand-in for the small CPU tensor protocol we consume."""

    def __init__(self, values, shape=(2, 2)):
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
        return type(self)(values, shape=(len(values),))

    def tolist(self):
        return list(self.values)

    def numel(self):
        return len(self.values)

    def min(self):
        return _Scalar(min(self.values))

    def max(self):
        return _Scalar(max(self.values))

    def mean(self):
        return _Scalar(sum(self.values) / len(self.values))


class StatisticsDisabledTensor(TinyCpuTensor):
    def min(self):
        raise RuntimeError("statistics disabled")

    def max(self):
        raise RuntimeError("statistics disabled")

    def mean(self):
        raise RuntimeError("statistics disabled")


class FullMaterializationForbiddenTensor(TinyCpuTensor):
    def tolist(self):
        if len(self.values) > 2:
            raise AssertionError("sample path materialized the entire tensor")
        return super().tolist()


class _HookHandle:
    def __init__(self):
        self.removed = False

    def remove(self):
        self.removed = True


class _HookableModule:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return _HookHandle()

    def emit(self, inputs, output):
        for hook in self.hooks:
            hook(self, inputs, output)


class _NamedModuleModel:
    def __init__(self):
        self.modules = {
            "model.visual.merger": _HookableModule(),
            "model.language_model.layers.0": _HookableModule(),
            "model.language_model.layers.2": _HookableModule(),
        }

    def named_modules(self):
        return self.modules.items()


def test_snapshot_converts_shape_dimensions_to_int_tuple():
    tensor = TinyCpuTensor([1.0, 2.0, 3.0, 4.0], shape=(True, 2))

    snapshot = snapshot_module.make_snapshot("activations", tensor)

    assert snapshot.shape == (1, 2)
    assert all(type(dimension) is int for dimension in snapshot.shape)


def test_snapshot_json_is_stable_and_standard():
    tensor = TinyCpuTensor([1.0, 2.0, 3.0, 4.0])

    rendered = snapshot_module.make_snapshot("activations", tensor, max_values=2).to_json()

    assert rendered == (
        '{"device":"cpu","dtype":"float32","maximum":4.0,"mean":2.5,'
        '"minimum":1.0,"name":"activations","sample":[1.0,2.0],"shape":[2,2]}'
    )
    assert json.loads(rendered)["shape"] == [2, 2]


def test_snapshot_truncates_sample_to_max_values():
    tensor = TinyCpuTensor([1.0, 2.0, 3.0, 4.0])

    snapshot = snapshot_module.make_snapshot("activations", tensor, max_values=3)

    assert snapshot.sample == [1.0, 2.0, 3.0]


def test_snapshot_slices_before_converting_values_to_a_python_list():
    tensor = FullMaterializationForbiddenTensor([1.0, 2.0, 3.0, 4.0])

    snapshot = snapshot_module.make_snapshot("activations", tensor, max_values=2)

    assert snapshot.sample == [1.0, 2.0]


def test_snapshot_disables_unavailable_statistics_safely():
    tensor = StatisticsDisabledTensor([5.0, 7.0], shape=(2,))

    snapshot = snapshot_module.make_snapshot("opaque", tensor)

    assert snapshot.minimum is None
    assert snapshot.maximum is None
    assert snapshot.mean is None
    assert snapshot.sample == [5.0, 7.0]


def test_snapshot_rejects_negative_sample_limit():
    with pytest.raises(ValueError, match="max_values must be non-negative"):
        snapshot_module.make_snapshot("bad", TinyCpuTensor([1.0]), max_values=-1)


def test_new_trace_document_contains_every_required_observation_stage():
    trace = trace_qwen_vl.new_trace_document(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        model_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
    )

    assert set(trace) == {
        "schema_version",
        "model",
        "software",
        "validation",
        "processor_outputs",
        "vision_grid_metadata",
        "merged_vision_features",
        "fused_input_sequence",
        "decoder_layers",
        "final_logits",
        "selected_next_token",
    }
    assert trace["model"]["revision"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert trace["validation"]["status"] == "Hardware Required"


def test_trace_hooks_capture_fused_sequence_at_layer_zero_even_when_unselected():
    model = _NamedModuleModel()
    trace = trace_qwen_vl.new_trace_document("model", "revision")

    handles = trace_qwen_vl._register_trace_hooks(model, [2], trace, max_values=1)
    model.modules["model.language_model.layers.0"].emit(
        (TinyCpuTensor([10.0], shape=(1, 1, 1)),),
        TinyCpuTensor([20.0], shape=(1, 1, 1)),
    )
    model.modules["model.language_model.layers.2"].emit(
        (TinyCpuTensor([30.0], shape=(1, 1, 1)),),
        TinyCpuTensor([40.0], shape=(1, 1, 1)),
    )

    assert trace["fused_input_sequence"]["name"] == "model.language_model.layers.0.input"
    assert set(trace["decoder_layers"]) == {"model.language_model.layers.2"}
    trace_qwen_vl._remove_hooks(handles)
    assert all(handle.removed for handle in handles)
