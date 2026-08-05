"""Run the repository's canonical raster request with native Qwen2.5-VL.

This production adapter is pinned to Transformers 5.9.0 Qwen2.5-VL. Heavy
dependencies and model weights are loaded only from the CLI execution path.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from typing import Any

from labs.common.canonical_request import (
    CANONICAL_IMAGE_SHA256,
    CanonicalRequest,
    load_canonical_request,
)
from labs.native_generation.generate import generate_cached_result
from labs.native_generation.qwen2_5_vl import Qwen25VLCachedAdapter


CANONICAL_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
CANONICAL_REQUESTED_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
CANONICAL_RESOLVED_MODEL_COMMIT = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
CANONICAL_RESOLVED_PROCESSOR_COMMIT = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
CANONICAL_TRANSFORMERS_VERSION = "5.9.0"
CANONICAL_MODEL_TYPE = "qwen2_5_vl"
CANONICAL_MODEL_CLASS = "Qwen2_5_VLForConditionalGeneration"
GENERATION_TRACE_SCHEMA = "qwen2.5-vl-canonical-generation-v2"
_BASELINE_EXPECTED = {
    "model_id": CANONICAL_MODEL_ID,
    "requested_revision": CANONICAL_REQUESTED_REVISION,
    "resolved_model_commit": CANONICAL_RESOLVED_MODEL_COMMIT,
    "resolved_processor_commit": CANONICAL_RESOLVED_PROCESSOR_COMMIT,
    "transformers_version": CANONICAL_TRANSFORMERS_VERSION,
    "model_type": CANONICAL_MODEL_TYPE,
    "model_class": CANONICAL_MODEL_CLASS,
    "image_sha256": CANONICAL_IMAGE_SHA256,
}
_VISUAL_INPUT_NAMES = {
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "mm_token_type_ids",
    "second_per_grid_ts",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the fixed raster request through a native Transformers 5.9.0 "
            "Qwen2.5-VL cached generation loop (Hardware Required)."
        )
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Guide repository root")
    parser.add_argument("--model", default=CANONICAL_MODEL_ID)
    parser.add_argument("--revision", default=CANONICAL_REQUESTED_REVISION)
    parser.add_argument("--device", default="auto", help="Model device or 'auto'")
    parser.add_argument("--output", required=True, type=Path)
    return parser


def _shape(value: object) -> list[int]:
    return [int(size) for size in getattr(value, "shape", ())]


def _tolist(value: object) -> object:
    current = value
    for method_name in ("detach", "cpu"):
        method = getattr(current, method_name, None)
        if callable(method):
            current = method()
    tolist = getattr(current, "tolist", None)
    if not callable(tolist):
        raise TypeError("processor grid must support tolist")
    return tolist()


def _step_document(step: object) -> dict[str, Any]:
    document = asdict(step)
    for name in (
        "input_shape",
        "attention_mask_shape",
        "cache_position",
        "position_ids_shape",
        "rope_deltas_shape",
        "logits_shape",
        "model_input_keys",
    ):
        if document[name] is not None:
            document[name] = list(document[name])
    return document


def _validate_request_asset(request: CanonicalRequest) -> str:
    if not request.image_path.is_file():
        raise FileNotFoundError("canonical raster asset is missing")
    digest = hashlib.sha256(request.image_path.read_bytes()).hexdigest()
    if digest != request.image_sha256:
        raise ValueError("canonical raster SHA-256 does not match request identity")
    if request.image_path.suffix.lower() != ".png" or request.image_media_type != "image/png":
        raise ValueError("canonical Qwen2.5-VL runner requires the fixed PNG raster")
    return digest


def _resolved_commit(subject: object) -> object | None:
    """Read exposed Hub commit evidence without guessing from requested revision."""
    candidates: list[str] = []

    def add(value: object) -> None:
        if isinstance(value, str) and value and value not in candidates:
            candidates.append(value)

    add(getattr(subject, "_commit_hash", None))
    config = getattr(subject, "config", None)
    add(getattr(config, "_commit_hash", None))
    for component_name in ("image_processor", "tokenizer", "video_processor"):
        component = getattr(subject, component_name, None)
        add(getattr(component, "_commit_hash", None))
        init_kwargs = getattr(component, "init_kwargs", None)
        if isinstance(init_kwargs, dict):
            add(init_kwargs.get("_commit_hash"))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return sorted(candidates)


def _baseline_observations(trace: dict[str, Any]) -> dict[str, object]:
    model = trace.get("model") if isinstance(trace.get("model"), dict) else {}
    software = trace.get("software") if isinstance(trace.get("software"), dict) else {}
    request = trace.get("request") if isinstance(trace.get("request"), dict) else {}
    image = request.get("image") if isinstance(request.get("image"), dict) else {}
    processor = trace.get("processor") if isinstance(trace.get("processor"), dict) else {}
    return {
        "model_id": model.get("id"),
        "requested_revision": model.get("requested_revision"),
        "resolved_model_commit": model.get("resolved_commit"),
        "resolved_processor_commit": processor.get("resolved_commit"),
        "transformers_version": software.get("transformers"),
        "model_type": model.get("model_type"),
        "model_class": model.get("class"),
        "image_sha256": image.get("sha256"),
    }


def _expected_validation_status(trace: dict[str, Any]) -> str:
    execution = trace.get("execution")
    if not isinstance(execution, dict) or execution.get("status") != "Succeeded":
        return "Hardware Required"
    observed = _baseline_observations(trace)
    return (
        "Verified"
        if all(observed[name] == expected for name, expected in _BASELINE_EXPECTED.items())
        else "Syntax/Logic Checked"
    )


def _finalize_baseline_validation(trace: dict[str, Any]) -> None:
    observed = _baseline_observations(trace)
    checks: dict[str, dict[str, object]] = {}
    for name, expected in _BASELINE_EXPECTED.items():
        value = observed[name]
        available = value is not None
        checks[name] = {
            "expected": expected,
            "observed": value,
            "matched": available and value == expected,
            "availability": available,
        }
    trace["validation"] = {
        "status": _expected_validation_status(trace),
        "baseline_checks": checks,
    }


def run_canonical_generation(
    *,
    model: object,
    processor: object,
    request: CanonicalRequest,
    eos_token_id: int | tuple[int, ...] | list[int],
    model_id: str,
    model_revision: str,
    transformers_version: str,
    torch_version: str | None = None,
) -> dict[str, Any]:
    """Execute the fixed request with supplied production or deterministic components."""
    image_sha256 = _validate_request_asset(request)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "path": str(request.image_path)},
                {"type": "text", "text": request.prompt},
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
    move = getattr(inputs, "to", None)
    if callable(move):
        embedding_weight = model.get_input_embeddings().weight
        inputs = move(embedding_weight.device)

    grid = inputs["image_grid_thw"]
    adapter = Qwen25VLCachedAdapter(model, inputs)
    result = generate_cached_result(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        request.max_new_tokens,
        eos_token_id,
        adapter=adapter,
    )
    decoded = processor.batch_decode(
        [list(result.generated_token_ids)],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    trace: dict[str, Any] = {
        "schema_version": GENERATION_TRACE_SCHEMA,
        "model": {
            "id": model_id,
            "requested_revision": model_revision,
            "revision": model_revision,
            "resolved_commit": _resolved_commit(model),
            "class": type(model).__name__,
            "model_type": getattr(getattr(model, "config", None), "model_type", None),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch_version,
            "transformers": transformers_version,
        },
        "request": {
            "image": {
                "identity": request.image_identity,
                "media_type": request.image_media_type,
                "sha256": image_sha256,
                "size_bytes": request.image_path.stat().st_size,
            },
            "prompt": request.prompt,
            "prompt_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
            "seed": request.seed,
            "decoding": "greedy",
            "max_new_tokens": request.max_new_tokens,
        },
        "processor": {
            "resolved_commit": _resolved_commit(processor),
            "input_shapes": {name: _shape(value) for name, value in inputs.items()},
            "image_grid_thw": {"shape": _shape(grid), "values": _tolist(grid)},
        },
        "generation": {
            "steps": [_step_document(step) for step in result.steps],
            "generated_token_ids": list(result.generated_token_ids),
            "text": decoded[0] if decoded else "",
            "stop_reason": result.stop_reason,
        },
        "execution": {"status": "Succeeded"},
        "validation": {},
    }
    _finalize_baseline_validation(trace)
    errors = validate_generation_trace(trace)
    if errors:
        raise RuntimeError("invalid canonical generation trace: " + "; ".join(errors))
    return trace


def validate_generation_trace(trace: dict[str, Any]) -> list[str]:
    """Return stable errors for safety-critical generation trace invariants."""
    errors: list[str] = []
    request = trace.get("request")
    if not isinstance(request, dict) or not isinstance(request.get("image"), dict):
        errors.append("request.image is missing")
    else:
        image = request["image"]
        if not image.get("identity"):
            errors.append("request.image.identity is missing")
        digest = image.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            errors.append("request.image.sha256 is invalid")

    processor = trace.get("processor")
    if not isinstance(processor, dict) or not isinstance(
        processor.get("image_grid_thw"), dict
    ):
        errors.append("processor.image_grid_thw is missing")

    validation = trace.get("validation")
    checks = validation.get("baseline_checks") if isinstance(validation, dict) else None
    observations = _baseline_observations(trace)
    if not isinstance(checks, dict):
        errors.append("validation.baseline_checks is missing")
    else:
        for name, expected in _BASELINE_EXPECTED.items():
            check = checks.get(name)
            observed = observations[name]
            available = observed is not None
            matched = available and observed == expected
            if not isinstance(check, dict):
                errors.append(f"validation.baseline_checks.{name} is missing")
                continue
            if check.get("expected") != expected:
                errors.append(f"validation.baseline_checks.{name}.expected is invalid")
            if check.get("observed") != observed:
                errors.append(f"validation.baseline_checks.{name}.observed is inconsistent")
            if check.get("availability") is not available:
                errors.append(f"validation.baseline_checks.{name}.availability is inconsistent")
            if check.get("matched") is not matched:
                errors.append(f"validation.baseline_checks.{name}.matched is inconsistent")
    expected_status = _expected_validation_status(trace)
    observed_status = validation.get("status") if isinstance(validation, dict) else None
    if observed_status != expected_status:
        errors.append(
            "validation.status is inconsistent with execution and baseline evidence: "
            f"expected {expected_status}, observed {observed_status}"
        )

    generation = trace.get("generation")
    if not isinstance(generation, dict):
        return [*errors, "generation is missing"]
    if "stop_reason" not in generation:
        errors.append("generation.stop_reason is missing")
    elif generation["stop_reason"] not in {"eos", "max_new_tokens"}:
        errors.append("generation.stop_reason is invalid")
    if not isinstance(generation.get("generated_token_ids"), list):
        errors.append("generation.generated_token_ids is missing")
    if not isinstance(generation.get("text"), str):
        errors.append("generation.text is missing")
    steps = generation.get("steps")
    if not isinstance(steps, list) or not steps:
        errors.append("generation.steps is missing")
        return errors
    for index, step in enumerate(steps):
        phase = step.get("phase")
        if phase not in {"prefill", "decode"}:
            errors.append(f"generation.steps[{index}].phase is invalid")
        input_shape = step.get("input_shape")
        if phase == "decode" and (not input_shape or input_shape[-1] != 1):
            errors.append(f"generation.steps[{index}] Decode input is not one token")
        before = step.get("cache_length_before")
        after = step.get("cache_length_after")
        if not input_shape or not isinstance(before, int) or after != before + input_shape[-1]:
            errors.append(f"generation.steps[{index}] cache progress is invalid")
        keys = set(step.get("model_input_keys", []))
        if phase == "decode" and keys & _VISUAL_INPUT_NAMES:
            errors.append(f"generation.steps[{index}] visual inputs leaked into Decode")
    return errors


def write_generation_trace(trace: dict[str, Any], output_path: Path) -> None:
    """Atomically persist a standards-compliant generation trace."""
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(trace, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp", text=True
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


def _load_and_run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as error:
        raise RuntimeError(
            "Canonical weight execution requires PyTorch and Transformers 5.9.0."
        ) from error
    request = load_canonical_request(args.root.expanduser().resolve())
    torch.manual_seed(request.seed)
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    load_kwargs: dict[str, Any] = {"revision": args.revision, "dtype": "auto"}
    if args.device == "auto":
        load_kwargs["device_map"] = "auto"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    if args.device != "auto":
        model = model.to(args.device)
    model.eval()
    if model.config.model_type != CANONICAL_MODEL_TYPE:
        raise ValueError("canonical runner supports only Qwen2.5-VL weights")
    eos_token_id = model.generation_config.eos_token_id
    if not isinstance(eos_token_id, (int, list, tuple)):
        raise ValueError("canonical runner requires integer eos_token_id values")
    trace = run_canonical_generation(
        model=model,
        processor=processor,
        request=request,
        eos_token_id=eos_token_id,
        model_id=args.model,
        model_revision=args.revision,
        transformers_version=transformers.__version__,
        torch_version=torch.__version__,
    )
    trace["execution"]["device"] = args.device
    errors = validate_generation_trace(trace)
    if errors:
        raise RuntimeError("invalid canonical generation trace: " + "; ".join(errors))
    return trace


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        trace = _load_and_run(args)
    except Exception as error:
        trace = {
            "schema_version": GENERATION_TRACE_SCHEMA,
            "execution": {
                "status": "Failed",
                "error": {"type": type(error).__name__, "message": "canonical generation failed"},
            },
            "validation": {"status": "Hardware Required"},
        }
        write_generation_trace(trace, args.output)
        return 1
    write_generation_trace(trace, args.output)
    print(f"wrote canonical generation trace ({trace['validation']['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CANONICAL_MODEL_CLASS",
    "CANONICAL_MODEL_ID",
    "CANONICAL_MODEL_TYPE",
    "CANONICAL_REQUESTED_REVISION",
    "CANONICAL_RESOLVED_MODEL_COMMIT",
    "CANONICAL_RESOLVED_PROCESSOR_COMMIT",
    "CANONICAL_TRANSFORMERS_VERSION",
    "GENERATION_TRACE_SCHEMA",
    "run_canonical_generation",
    "validate_generation_trace",
    "write_generation_trace",
]
