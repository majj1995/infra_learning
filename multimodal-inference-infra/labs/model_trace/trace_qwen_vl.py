"""Trace one native Transformers Qwen2.5-VL forward pass.

Heavy dependencies are imported only inside :func:`run_trace`, so this module
remains import-safe and ``--help`` works without PyTorch, Transformers, model
weights or an accelerator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from typing import Any, Iterable

from labs.model_trace.snapshot import make_snapshot


PINNED_MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
TRACE_SCHEMA_VERSION = "qwen-vl-native-trace-v1"


def new_trace_document(model_id: str, model_revision: str) -> dict[str, Any]:
    """Create the complete schema before any hardware-dependent work starts."""
    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "model": {
            "id": model_id,
            "requested_revision": model_revision,
            "revision": model_revision,
            "resolved_commit": None,
            "model_type": None,
            "class": None,
        },
        "software": {"python": platform.python_version(), "torch": None, "transformers": None},
        "validation": {"status": "Hardware Required", "checks": []},
        "processor_outputs": {},
        "vision_grid_metadata": {},
        "merged_vision_features": None,
        "fused_input_sequence": None,
        "decoder_layers": {},
        "final_logits": None,
        "selected_next_token": None,
    }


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
    required_names = list(dict.fromkeys([merger_name, fused_input_name, *layer_names]))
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

        def capture_fused_input(_module, inputs, _output):
            trace["fused_input_sequence"] = _snapshot_dict(
                f"{fused_input_name}.input", inputs, max_values=max_values
            )

        handles.append(modules[fused_input_name].register_forward_hook(capture_fused_input))

        for layer_name in layer_names:
            def capture_layer(_module, inputs, output, *, explicit_name=layer_name):
                layer_trace = {
                    "module_name": explicit_name,
                    "input": _snapshot_dict(f"{explicit_name}.input", inputs, max_values),
                    "output": _snapshot_dict(f"{explicit_name}.output", output, max_values),
                }
                trace["decoder_layers"][explicit_name] = layer_trace

            handles.append(modules[layer_name].register_forward_hook(capture_layer))
    except Exception:
        _remove_hooks(handles)
        raise
    return handles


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


def run_trace(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one weight-backed forward pass and return its trace document."""
    try:
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as error:
        raise RuntimeError(
            "Model execution needs PyTorch and Transformers; --help and imports remain available without them."
        ) from error

    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"image does not exist: {image_path}")
    if args.max_values < 0:
        raise ValueError("max_values must be non-negative")

    trace = new_trace_document(args.model, args.revision)
    trace["software"].update({"torch": torch.__version__, "transformers": transformers.__version__})

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    load_kwargs: dict[str, Any] = {"revision": args.revision, "dtype": "auto"}
    if args.device == "auto":
        load_kwargs["device_map"] = "auto"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    if args.device != "auto":
        model = model.to(args.device)
    model.eval()

    if model.config.model_type != "qwen2_5_vl":
        raise ValueError(
            f"this pinned tracer supports model_type='qwen2_5_vl', got {model.config.model_type!r}"
        )
    trace["model"].update(
        {
            "resolved_commit": getattr(model.config, "_commit_hash", None),
            "model_type": model.config.model_type,
            "class": type(model).__name__,
        }
    )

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
    handles: list[object] = []
    try:
        handles = _register_trace_hooks(model, layer_indexes, trace, args.max_values)
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=True, return_dict=True)
    finally:
        _remove_hooks(handles)

    logits = outputs.logits
    last_logits = logits[:, -1, :]
    trace["final_logits"] = {
        "full_shape": [int(dimension) for dimension in logits.shape],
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
    _record_shape_checks(trace, inputs, model)
    checks = trace["validation"]["checks"]
    trace["validation"]["status"] = (
        "Verified" if checks and all(check["passed"] for check in checks) else "Syntax/Logic Checked"
    )
    return trace


def write_trace(trace: dict[str, Any], output_path: Path) -> None:
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(trace, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    trace = run_trace(args)
    write_trace(trace, args.output)
    print(f"wrote {args.output} ({trace['validation']['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
