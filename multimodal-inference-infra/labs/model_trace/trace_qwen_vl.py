"""Trace one native Transformers Qwen2.5-VL forward pass.

Heavy dependencies are imported only inside :func:`run_trace`, so this module
remains import-safe and ``--help`` works without PyTorch, Transformers, model
weights or an accelerator.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from typing import Any, Iterable

from labs.model_trace.snapshot import make_snapshot


PINNED_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
PINNED_MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
PINNED_TRANSFORMERS_VERSION = "5.9.0"
TRACE_SCHEMA_VERSION = "qwen-vl-native-trace-v2"
_SAFE_STAGES = {
    "initialization",
    "dependency_import",
    "input_validation",
    "processor_loading",
    "model_loading",
    "model_validation",
    "input_processing",
    "model_forward",
    "trace_finalization",
    "write_trace",
    "complete",
}


def new_trace_document(model_id: str, model_revision: str) -> dict[str, Any]:
    """Create the complete schema before any hardware-dependent work starts."""
    safe_model_id = _safe_model_identifier(model_id)
    safe_revision = _safe_revision(model_revision)
    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "model": {
            "id": safe_model_id,
            "requested_revision": safe_revision,
            "revision": safe_revision,
            "resolved_commit": None,
            "model_type": None,
            "class": None,
            "vocab_size": None,
            "hidden_size": None,
        },
        "software": {"python": platform.python_version(), "torch": None, "transformers": None},
        "execution": {"status": "Not Started", "stage": "initialization", "error": None},
        "validation": {
            "status": "Hardware Required",
            "baseline": {
                "model_id": PINNED_MODEL_ID,
                "model_revision": PINNED_MODEL_REVISION,
                "transformers_version": PINNED_TRANSFORMERS_VERSION,
            },
            "checks": [],
        },
        "processor_outputs": {},
        "vision_grid_metadata": {},
        "merged_vision_features": None,
        "fused_input_sequence": None,
        "decoder_layers": {},
        "final_logits": None,
        "selected_next_token": None,
    }


def _safe_model_identifier(value: str) -> str:
    """Keep ordinary Hub IDs while redacting local paths and opaque values."""
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value):
        return value
    return "<local-checkpoint>"


def _safe_revision(value: str) -> str:
    return value if re.fullmatch(r"[A-Za-z0-9._-]{1,128}", value) else "<revision>"


def _record_failure(
    trace: dict[str, Any], error: BaseException, *, stage: str | None = None
) -> None:
    controlled_stage = stage or trace.get("execution", {}).get("stage")
    if controlled_stage not in _SAFE_STAGES:
        controlled_stage = "initialization"
    error_type = type(error).__name__
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", error_type):
        error_type = "Exception"
    trace["execution"].update(
        {
            "status": "Failed",
            "stage": controlled_stage,
            "error": {
                "type": error_type,
                "message": f"Trace failed during {controlled_stage}.",
            },
        }
    )
    trace["validation"]["status"] = "Hardware Required"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a native Transformers Qwen2.5-VL forward pass and save bounded "
            "tensor observations as JSON. Model execution requires compatible weights and hardware."
        )
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("--revision", default=PINNED_MODEL_REVISION, help="Exact Hub revision or local revision label")
    parser.add_argument("--image", required=True, type=Path, help="Local input image path")
    parser.add_argument("--prompt", required=True, help="Text prompt paired with the image")
    parser.add_argument("--output", required=True, type=Path, help="Destination trace JSON path")
    parser.add_argument(
        "--layers",
        default="0,-1",
        help="Comma-separated decoder-layer indexes; negative indexes count from the end",
    )
    parser.add_argument("--device", default="auto", help="PyTorch device, or 'auto' for Accelerate placement")
    parser.add_argument("--max-values", default=8, type=int, help="Maximum sampled values per tensor")
    return parser


def _tensor_like(value: object) -> bool:
    return all(hasattr(value, attribute) for attribute in ("shape", "dtype", "device"))


def _first_tensor(value: object) -> object | None:
    if _tensor_like(value):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, dict):
        for item in value.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def _snapshot_dict(name: str, value: object, max_values: int) -> dict[str, Any] | None:
    tensor = _first_tensor(value)
    if tensor is None:
        return None
    return make_snapshot(name, tensor, max_values=max_values).to_dict()


def _normalise_layer_indexes(raw: str, layer_count: int) -> list[int]:
    if layer_count <= 0:
        raise ValueError("model has no decoder layers")
    indexes: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        index = int(item)
        if index < 0:
            index += layer_count
        if index < 0 or index >= layer_count:
            raise ValueError(f"decoder layer index {item} is outside [0, {layer_count - 1}]")
        if index not in indexes:
            indexes.append(index)
    if not indexes:
        raise ValueError("at least one decoder layer must be selected")
    return indexes


def _register_trace_hooks(
    model: object,
    layer_indexes: Iterable[int],
    trace: dict[str, Any],
    max_values: int,
) -> list[object]:
    """Register hooks by exact Transformers module name.

    No class-name guessing is used: a revision with a different module tree is
    rejected rather than silently producing a misleading trace.
    """
    modules = dict(model.named_modules())
    merger_name = "model.visual.merger"
    fused_input_name = "model.language_model.layers.0"
    layer_names = [f"model.language_model.layers.{index}" for index in layer_indexes]
    observed_layer_names = list(dict.fromkeys([fused_input_name, *layer_names]))
    required_names = [merger_name, *observed_layer_names]
    missing = [name for name in required_names if name not in modules]
    if missing:
        raise RuntimeError("pinned Qwen2.5-VL module names not found: " + ", ".join(missing))

    handles: list[object] = []
    try:
        def capture_merger(_module, _inputs, output):
            trace["merged_vision_features"] = _snapshot_dict(
                merger_name, output, max_values=max_values
            )

        handles.append(modules[merger_name].register_forward_hook(capture_merger))

        selected_layer_names = set(layer_names)
        for layer_name in observed_layer_names:
            def capture_layer(_module, inputs, output, *, explicit_name=layer_name):
                input_snapshot = _snapshot_dict(f"{explicit_name}.input", inputs, max_values)
                if explicit_name == fused_input_name:
                    trace["fused_input_sequence"] = input_snapshot
                if explicit_name not in selected_layer_names:
                    return
                layer_trace = {
                    "module_name": explicit_name,
                    "input": input_snapshot,
                    "output": _snapshot_dict(f"{explicit_name}.output", output, max_values),
                }
                trace["decoder_layers"][explicit_name] = layer_trace

            handles.append(modules[layer_name].register_forward_hook(capture_layer))
    except Exception:
        _remove_hooks(handles)
        raise
    return handles


def _run_model_forward(
    torch_module: object,
    model: object,
    inputs: object,
    layer_indexes: Iterable[int],
    trace: dict[str, Any],
    max_values: int,
) -> object:
    """Run one bounded-logits forward and always remove every registered hook."""
    handles: list[object] = []
    try:
        handles = _register_trace_hooks(model, layer_indexes, trace, max_values)
        with torch_module.inference_mode():
            return model(
                **inputs,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
    finally:
        _remove_hooks(handles)


def _remove_hooks(handles: Iterable[object]) -> None:
    for handle in handles:
        remove = getattr(handle, "remove", None)
        if callable(remove):
            remove()


def _move_inputs_to_model_device(inputs: object, model: object) -> object:
    embedding_weight = model.get_input_embeddings().weight
    return inputs.to(embedding_weight.device)


def _record_processor_outputs(trace: dict[str, Any], inputs: object, max_values: int) -> None:
    for name, value in inputs.items():
        snapshot = _snapshot_dict(f"processor.{name}", value, max_values)
        if snapshot is not None:
            trace["processor_outputs"][name] = snapshot
    for grid_name in ("image_grid_thw", "video_grid_thw"):
        value = inputs.get(grid_name)
        if value is None:
            continue
        cpu_value = value.detach().cpu()
        trace["vision_grid_metadata"][grid_name] = {
            "shape": [int(dimension) for dimension in value.shape],
            "values": cpu_value.tolist(),
        }


def _record_shape_checks(trace: dict[str, Any], inputs: object, model: object) -> None:
    image_grid = inputs.get("image_grid_thw")
    if image_grid is None:
        return
    merge = int(model.config.vision_config.spatial_merge_size)
    expected = int((image_grid.prod(-1) // (merge**2)).sum().item())
    placeholder_count = int((inputs["input_ids"] == model.config.image_token_id).sum().item())
    merged = trace["merged_vision_features"]
    merged_count = merged["shape"][0] if merged is not None else None
    trace["validation"]["checks"].extend(
        [
            {
                "name": "image_placeholders_equal_merged_tokens",
                "expected": expected,
                "observed": placeholder_count,
                "passed": placeholder_count == expected,
            },
            {
                "name": "merger_output_equal_merged_tokens",
                "expected": expected,
                "observed": merged_count,
                "passed": merged_count == expected,
            },
        ]
    )


def _add_validation_check(
    trace: dict[str, Any],
    name: str,
    expected: object,
    observed: object,
    passed: bool,
) -> None:
    trace["validation"]["checks"].append(
        {"name": name, "expected": expected, "observed": observed, "passed": bool(passed)}
    )


def _snapshot_shape(snapshot: object) -> list[int] | None:
    if not isinstance(snapshot, dict):
        return None
    shape = snapshot.get("shape")
    if not isinstance(shape, (list, tuple)):
        return None
    return [int(dimension) for dimension in shape]


def finalize_trace_validation(trace: dict[str, Any], selected_layer_names: Iterable[str]) -> None:
    """Validate the pinned baseline and every required observation invariant."""
    selected = list(selected_layer_names)
    model = trace["model"]
    software = trace["software"]
    execution = trace["execution"]
    existing_checks = {
        check.get("name"): check
        for check in trace["validation"]["checks"]
        if isinstance(check, dict)
    }
    required_runtime_checks = [
        "image_placeholders_equal_merged_tokens",
        "merger_output_equal_merged_tokens",
    ]
    observed_runtime_checks = [
        name
        for name in required_runtime_checks
        if existing_checks.get(name, {}).get("passed") is True
    ]
    _add_validation_check(
        trace,
        "runtime_shape_checks_complete",
        required_runtime_checks,
        observed_runtime_checks,
        observed_runtime_checks == required_runtime_checks,
    )

    baseline_checks = [
        (
            "execution_succeeded",
            "Succeeded",
            execution.get("status"),
            execution.get("status") == "Succeeded",
        ),
        (
            "pinned_model_id",
            PINNED_MODEL_ID,
            model.get("id"),
            model.get("id") == PINNED_MODEL_ID,
        ),
        (
            "requested_model_revision",
            PINNED_MODEL_REVISION,
            model.get("requested_revision"),
            model.get("requested_revision") == PINNED_MODEL_REVISION,
        ),
        (
            "resolved_model_revision",
            PINNED_MODEL_REVISION,
            model.get("resolved_commit"),
            model.get("resolved_commit") == PINNED_MODEL_REVISION,
        ),
        (
            "pinned_transformers_version",
            PINNED_TRANSFORMERS_VERSION,
            software.get("transformers"),
            software.get("transformers") == PINNED_TRANSFORMERS_VERSION,
        ),
        (
            "pinned_model_type",
            "qwen2_5_vl",
            model.get("model_type"),
            model.get("model_type") == "qwen2_5_vl",
        ),
        (
            "pinned_model_class",
            "Qwen2_5_VLForConditionalGeneration",
            model.get("class"),
            model.get("class") == "Qwen2_5_VLForConditionalGeneration",
        ),
    ]
    for name, expected, observed, passed in baseline_checks:
        _add_validation_check(trace, name, expected, observed, passed)

    processor_outputs = trace.get("processor_outputs", {})
    required_processor = [
        "attention_mask",
        "image_grid_thw",
        "input_ids",
        "mm_token_type_ids",
        "pixel_values",
    ]
    observed_processor = sorted(name for name in required_processor if name in processor_outputs)
    _add_validation_check(
        trace,
        "required_processor_outputs_present",
        required_processor,
        observed_processor,
        observed_processor == required_processor,
    )

    grid_present = "image_grid_thw" in trace.get("vision_grid_metadata", {})
    _add_validation_check(trace, "vision_grid_metadata_present", True, grid_present, grid_present)

    merged_shape = _snapshot_shape(trace.get("merged_vision_features"))
    fused_shape = _snapshot_shape(trace.get("fused_input_sequence"))
    _add_validation_check(
        trace, "merged_vision_features_present", True, merged_shape is not None, merged_shape is not None
    )
    _add_validation_check(
        trace, "fused_input_sequence_present", True, fused_shape is not None, fused_shape is not None
    )
    expected_merged_width = model.get("hidden_size")
    observed_merged_width = merged_shape[-1] if merged_shape and len(merged_shape) == 2 else None
    _add_validation_check(
        trace,
        "merged_feature_width",
        expected_merged_width,
        observed_merged_width,
        expected_merged_width is not None and observed_merged_width == expected_merged_width,
    )

    input_shape = _snapshot_shape(processor_outputs.get("input_ids"))
    hidden_size = model.get("hidden_size")
    expected_fused_shape = (
        [input_shape[0], input_shape[1], int(hidden_size)]
        if input_shape is not None and len(input_shape) == 2 and hidden_size is not None
        else None
    )
    _add_validation_check(
        trace,
        "fused_shape_matches_input_sequence",
        expected_fused_shape,
        fused_shape,
        expected_fused_shape is not None and fused_shape == expected_fused_shape,
    )

    decoder_layers = trace.get("decoder_layers", {})
    observed_layers = sorted(name for name in selected if name in decoder_layers)
    _add_validation_check(
        trace,
        "selected_decoder_layers_present",
        sorted(selected),
        observed_layers,
        observed_layers == sorted(selected),
    )
    layer_shapes_valid = bool(selected)
    for layer_name in selected:
        layer_trace = decoder_layers.get(layer_name, {})
        layer_shapes_valid = layer_shapes_valid and (
            _snapshot_shape(layer_trace.get("input")) == expected_fused_shape
            and _snapshot_shape(layer_trace.get("output")) == expected_fused_shape
        )
    _add_validation_check(
        trace,
        "selected_decoder_layer_shapes",
        expected_fused_shape,
        "all match" if layer_shapes_valid else "missing or mismatched",
        layer_shapes_valid,
    )

    final_logits = trace.get("final_logits") or {}
    vocab_size = model.get("vocab_size")
    expected_logical = (
        [input_shape[0], input_shape[1], int(vocab_size)]
        if input_shape is not None and len(input_shape) == 2 and vocab_size is not None
        else None
    )
    expected_materialized = (
        [input_shape[0], 1, int(vocab_size)]
        if input_shape is not None and len(input_shape) == 2 and vocab_size is not None
        else None
    )
    expected_last = (
        [input_shape[0], int(vocab_size)]
        if input_shape is not None and len(input_shape) == 2 and vocab_size is not None
        else None
    )
    for name, expected, observed in (
        ("logical_full_logits_shape", expected_logical, final_logits.get("logical_full_shape")),
        ("materialized_last_logits_shape", expected_materialized, final_logits.get("materialized_shape")),
        ("last_position_logits_shape", expected_last, _snapshot_shape(final_logits.get("last_position"))),
    ):
        _add_validation_check(
            trace, name, expected, observed, expected is not None and observed == expected
        )

    selected_next = trace.get("selected_next_token") or {}
    ids = selected_next.get("ids")
    expected_batch = input_shape[0] if input_shape is not None and len(input_shape) == 2 else None
    _add_validation_check(
        trace,
        "selected_next_token_batch",
        expected_batch,
        len(ids) if isinstance(ids, list) else None,
        expected_batch is not None and isinstance(ids, list) and len(ids) == expected_batch,
    )
    _add_validation_check(
        trace,
        "selected_next_token_policy",
        "greedy_argmax",
        selected_next.get("policy"),
        selected_next.get("policy") == "greedy_argmax",
    )

    checks = trace["validation"]["checks"]
    trace["validation"]["status"] = (
        "Verified" if checks and all(check.get("passed") is True for check in checks) else "Syntax/Logic Checked"
    )


def run_trace(args: argparse.Namespace, trace: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one weight-backed forward pass and return its trace document."""
    trace = trace if trace is not None else new_trace_document(
        _safe_model_identifier(args.model), _safe_revision(args.revision)
    )
    trace["execution"].update({"status": "Running", "stage": "dependency_import", "error": None})
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Model execution needs PyTorch and Transformers; --help and imports remain available without them."
        ) from error
    trace["software"]["torch"] = torch.__version__
    try:
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as error:
        raise RuntimeError(
            "Model execution needs PyTorch and Transformers; --help and imports remain available without them."
        ) from error
    trace["software"]["transformers"] = transformers.__version__

    trace["execution"]["stage"] = "input_validation"
    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"image does not exist: {image_path}")
    if args.max_values < 0:
        raise ValueError("max_values must be non-negative")

    trace["execution"]["stage"] = "processor_loading"
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    load_kwargs: dict[str, Any] = {"revision": args.revision, "dtype": "auto"}
    if args.device == "auto":
        load_kwargs["device_map"] = "auto"
    trace["execution"]["stage"] = "model_loading"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    if args.device != "auto":
        model = model.to(args.device)
    model.eval()

    trace["execution"]["stage"] = "model_validation"
    if model.config.model_type != "qwen2_5_vl":
        raise ValueError(
            f"this pinned tracer supports model_type='qwen2_5_vl', got {model.config.model_type!r}"
        )
    trace["model"].update(
        {
            "resolved_commit": getattr(model.config, "_commit_hash", None),
            "model_type": model.config.model_type,
            "class": type(model).__name__,
            "vocab_size": int(model.config.text_config.vocab_size),
            "hidden_size": int(model.config.text_config.hidden_size),
        }
    )

    trace["execution"]["stage"] = "input_processing"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "path": str(image_path)},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    _record_processor_outputs(trace, inputs, max_values=args.max_values)
    inputs = _move_inputs_to_model_device(inputs, model)

    layer_count = len(model.model.language_model.layers)
    layer_indexes = _normalise_layer_indexes(args.layers, layer_count)
    trace["execution"]["stage"] = "model_forward"
    outputs = _run_model_forward(
        torch, model, inputs, layer_indexes, trace, max_values=args.max_values
    )

    logits = outputs.logits
    last_logits = logits[:, -1, :]
    input_shape = [int(dimension) for dimension in inputs["input_ids"].shape]
    vocab_size = int(model.config.text_config.vocab_size)
    trace["final_logits"] = {
        "logical_full_shape": [input_shape[0], input_shape[1], vocab_size],
        "materialized_shape": [int(dimension) for dimension in logits.shape],
        "last_position": make_snapshot(
            "final_logits.last_position", last_logits, max_values=args.max_values
        ).to_dict(),
    }
    next_ids = last_logits.argmax(dim=-1)
    trace["selected_next_token"] = {
        "ids": [int(token_id) for token_id in next_ids.detach().cpu().tolist()],
        "text": processor.batch_decode(next_ids.detach().cpu(), skip_special_tokens=False),
        "policy": "greedy_argmax",
    }
    trace["execution"]["stage"] = "trace_finalization"
    _record_shape_checks(trace, inputs, model)
    trace["execution"].update({"status": "Succeeded", "stage": "complete", "error": None})
    selected_layer_names = [f"model.language_model.layers.{index}" for index in layer_indexes]
    finalize_trace_validation(trace, selected_layer_names)
    return trace


def write_trace(trace: dict[str, Any], output_path: Path) -> None:
    """Atomically replace *output_path* with standards-compliant trace JSON."""
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(trace, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    trace = new_trace_document(
        _safe_model_identifier(args.model), _safe_revision(args.revision)
    )

    # Leave a valid schema behind even if the process or a later write fails.
    try:
        write_trace(trace, args.output)
    except Exception:
        print("trace initialization could not be persisted", file=sys.stderr)
        return 1

    return_code = 0
    try:
        run_trace(args, trace=trace)
    except Exception as error:
        _record_failure(trace, error)
        return_code = 1

    try:
        write_trace(trace, args.output)
    except Exception as error:
        _record_failure(trace, error, stage="write_trace")
        return_code = 1
        try:
            write_trace(trace, args.output)
        except Exception:
            print("trace persistence failed; the initial diagnostic remains", file=sys.stderr)
            return 1

    if return_code:
        print(
            f"trace failed during {trace['execution']['stage']}; diagnostic persisted",
            file=sys.stderr,
        )
    else:
        print(f"wrote trace ({trace['validation']['status']})")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
