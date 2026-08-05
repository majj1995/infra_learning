"""Explicit, engine-free autoregressive generation loops."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib
from time import perf_counter
from typing import TYPE_CHECKING, Any, Protocol

from labs.native_generation.sampling import greedy_token

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class GenerationStep:
    token_id: int
    position: int
    logits_shape: tuple[int, ...]
    cache_length: int
    elapsed_ms: float


@dataclass(frozen=True)
class CachedGenerationStep:
    """One observable Prefill or Decode boundary in a cached run."""

    phase: str
    token_id: int
    position: int
    input_shape: tuple[int, ...]
    attention_mask_shape: tuple[int, ...]
    cache_position: tuple[int, ...]
    position_ids_shape: tuple[int, ...] | None
    rope_deltas_shape: tuple[int, ...] | None
    logits_shape: tuple[int, ...]
    cache_length_before: int
    cache_length_after: int
    model_input_keys: tuple[str, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class CachedGenerationResult:
    """Complete cached-loop outcome, including an explicit termination cause."""

    sequence: Any
    generated_token_ids: tuple[int, ...]
    steps: tuple[CachedGenerationStep, ...]
    stop_reason: str


class CachedGenerationAdapter(Protocol):
    """Model-specific preparation boundary used by the cached loop."""

    def prepare_inputs(
        self,
        *,
        phase: str,
        input_ids: object,
        attention_mask: object,
        cache_position: object,
        past_key_values: object | None,
    ) -> dict[str, Any]: ...

    def observe_outputs(self, *, phase: str, outputs: object) -> None: ...


class _DecoderOnlyCachedAdapter:
    def prepare_inputs(
        self,
        *,
        phase: str,
        input_ids: object,
        attention_mask: object,
        cache_position: object,
        past_key_values: object | None,
    ) -> dict[str, Any]:
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "use_cache": True,
            "return_dict": True,
        }

    def observe_outputs(self, *, phase: str, outputs: object) -> None:
        return None


def generate_naive(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    max_new_tokens: int,
    eos_token_id: int | tuple[int, ...] | list[int],
) -> tuple["torch.Tensor", list[GenerationStep]]:
    """Generate greedily by forwarding the entire growing sequence each step.

    Rows must be unpadded or left-padded; right padding is rejected before
    the first forward so the final logits column always belongs to a token.
    """
    _validate_generation_inputs(input_ids, attention_mask, max_new_tokens)
    sequence = input_ids
    mask = attention_mask
    steps: list[GenerationStep] = []

    with _inference_context(input_ids):
        for _ in range(max_new_tokens):
            position = int(sequence.shape[1])
            cache_position = _new_positions(sequence, 0, position)

            started = perf_counter()
            outputs = model(
                input_ids=sequence,
                attention_mask=mask,
                cache_position=cache_position,
                use_cache=False,
                return_dict=True,
            )
            next_logits = outputs.logits[:, -1, :]
            next_token = greedy_token(next_logits)
            sequence = _concat_columns(sequence, next_token.unsqueeze(-1))
            mask = _append_attention(mask)
            elapsed_ms = (perf_counter() - started) * 1000.0

            steps.append(
                GenerationStep(
                    token_id=_first_token_id(next_token),
                    position=position,
                    logits_shape=tuple(int(size) for size in next_logits.shape),
                    cache_length=0,
                    elapsed_ms=elapsed_ms,
                )
            )
            if _all_tokens_equal(next_token, eos_token_id):
                break
    return sequence, steps


def generate_cached(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    max_new_tokens: int,
    eos_token_id: int | tuple[int, ...] | list[int],
) -> tuple["torch.Tensor", list[GenerationStep]]:
    """Generate greedily with one full Prefill then one-token Decode forwards.

    Rows must be unpadded or left-padded; right padding is rejected before
    the first forward so the final logits column always belongs to a token.
    """
    result = generate_cached_result(
        model,
        input_ids,
        attention_mask,
        max_new_tokens,
        eos_token_id,
    )
    steps = [
        GenerationStep(
            token_id=step.token_id,
            position=step.position,
            logits_shape=step.logits_shape,
            cache_length=step.cache_length_after,
            elapsed_ms=step.elapsed_ms,
        )
        for step in result.steps
    ]
    return result.sequence, steps


def generate_cached_result(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    max_new_tokens: int,
    eos_token_id: int | tuple[int, ...] | list[int],
    *,
    adapter: CachedGenerationAdapter | None = None,
) -> CachedGenerationResult:
    """Run cached generation through an explicit model-specific adapter."""
    _validate_generation_inputs(input_ids, attention_mask, max_new_tokens)
    active_adapter = adapter if adapter is not None else _DecoderOnlyCachedAdapter()
    sequence = input_ids
    mask = attention_mask
    model_input = input_ids
    cache: object | None = None
    generated_token_ids: list[int] = []
    steps: list[CachedGenerationStep] = []
    stop_reason = "max_new_tokens"

    with _inference_context(input_ids):
        for step_index in range(max_new_tokens):
            phase = "prefill" if step_index == 0 else "decode"
            input_length = int(model_input.shape[1])
            if phase == "decode" and input_length != 1:
                raise RuntimeError("cached Decode must receive exactly one new token")
            cache_length_before = 0 if cache is None else _cache_length(cache)
            cache_position = _new_positions(
                model_input,
                cache_length_before,
                cache_length_before + input_length,
            )
            position = int(sequence.shape[1])
            call_kwargs = active_adapter.prepare_inputs(
                phase=phase,
                input_ids=model_input,
                attention_mask=mask,
                cache_position=cache_position,
                past_key_values=cache,
            )

            started = perf_counter()
            outputs = model(**call_kwargs)
            active_adapter.observe_outputs(phase=phase, outputs=outputs)
            next_logits = outputs.logits[:, -1, :]
            next_token = greedy_token(next_logits)
            cache = getattr(outputs, "past_key_values", None)
            if cache is None:
                raise RuntimeError("cached generation requires model past_key_values")
            cache_length_after = _cache_length(cache)
            expected_cache_length = cache_length_before + input_length
            if cache_length_after != expected_cache_length:
                raise RuntimeError(
                    "cache length did not advance by model input length: "
                    f"expected {expected_cache_length}, observed {cache_length_after}"
                )

            token_id = _first_token_id(next_token)
            generated_token_ids.append(token_id)
            sequence = _concat_columns(sequence, next_token.unsqueeze(-1))
            mask = _append_attention(mask)
            elapsed_ms = (perf_counter() - started) * 1000.0
            position_ids = call_kwargs.get("position_ids")
            rope_deltas = call_kwargs.get("rope_deltas")
            steps.append(
                CachedGenerationStep(
                    phase=phase,
                    token_id=token_id,
                    position=position,
                    input_shape=_shape_of(model_input),
                    attention_mask_shape=_shape_of(call_kwargs["attention_mask"]),
                    cache_position=tuple(int(value) for value in cache_position.tolist()),
                    position_ids_shape=_optional_shape(position_ids),
                    rope_deltas_shape=_optional_shape(rope_deltas),
                    logits_shape=_shape_of(next_logits),
                    cache_length_before=cache_length_before,
                    cache_length_after=cache_length_after,
                    model_input_keys=tuple(sorted(call_kwargs)),
                    elapsed_ms=elapsed_ms,
                )
            )
            if _all_tokens_equal(next_token, eos_token_id):
                stop_reason = "eos"
                break

            model_input = next_token.unsqueeze(-1)

    return CachedGenerationResult(
        sequence=sequence,
        generated_token_ids=tuple(generated_token_ids),
        steps=tuple(steps),
        stop_reason=stop_reason,
    )


def _validate_generation_inputs(
    input_ids: object, attention_mask: object, max_new_tokens: int
) -> None:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    input_shape = tuple(int(size) for size in getattr(input_ids, "shape", ()))
    mask_shape = tuple(int(size) for size in getattr(attention_mask, "shape", ()))
    if len(input_shape) != 2 or input_shape[0] <= 0 or input_shape[1] <= 0:
        raise ValueError("input_ids must have non-empty [batch, sequence] shape")
    if mask_shape != input_shape:
        raise ValueError("input_ids and attention_mask must have the same shape")
    mask_values = attention_mask.tolist()  # type: ignore[attr-defined]
    for row in mask_values:
        seen_valid = False
        for value in row:
            bit = int(value)
            if bit not in (0, 1):
                raise ValueError("attention_mask must contain only zeros and ones")
            if bit == 1:
                seen_valid = True
            elif seen_valid:
                raise ValueError(
                    "generation supports only unpadded or left-padded attention masks"
                )
        if not seen_valid:
            raise ValueError("each attention_mask row must contain a valid token")


def _shape_of(value: object) -> tuple[int, ...]:
    return tuple(int(size) for size in getattr(value, "shape", ()))


def _optional_shape(value: object | None) -> tuple[int, ...] | None:
    return None if value is None else _shape_of(value)


def _new_positions(reference: object, start: int, stop: int) -> object:
    values = list(range(start, stop))
    new_tensor = getattr(reference, "new_tensor", None)
    if callable(new_tensor):
        return new_tensor(values)
    raise TypeError("input tensor must support new_tensor for cache_position")


def _concat_columns(left: object, right: object) -> object:
    concatenate = getattr(left, "concat", None)
    if callable(concatenate):
        return concatenate(right, dim=1)
    try:
        torch_module = importlib.import_module("torch")
    except ModuleNotFoundError as error:
        raise RuntimeError("generation with this tensor type requires PyTorch") from error
    return torch_module.cat((left, right), dim=1)


def _append_attention(attention_mask: object) -> object:
    batch_size = int(attention_mask.shape[0])  # type: ignore[attr-defined]
    new_ones = getattr(attention_mask, "new_ones", None)
    if not callable(new_ones):
        raise TypeError("attention_mask must support new_ones")
    return _concat_columns(attention_mask, new_ones((batch_size, 1)))


def _first_token_id(token_ids: object) -> int:
    values = token_ids.tolist()  # type: ignore[attr-defined]
    return int(values[0])


def _all_tokens_equal(
    token_ids: object, expected: int | tuple[int, ...] | list[int]
) -> bool:
    values = token_ids.tolist()  # type: ignore[attr-defined]
    expected_ids = {expected} if isinstance(expected, int) else set(expected)
    if not expected_ids or not all(isinstance(value, int) for value in expected_ids):
        raise ValueError("eos_token_id must contain at least one integer")
    return bool(values) and all(int(value) in expected_ids for value in values)


def _cache_length(cache: object) -> int:
    get_seq_length = getattr(cache, "get_seq_length", None)
    if callable(get_seq_length):
        return int(get_seq_length())
    try:
        key = cache[0][0]  # type: ignore[index]
        return int(key.shape[-2])
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise TypeError("cache must expose get_seq_length or legacy layer K/V") from error


def _inference_context(input_ids: object):
    """Use torch.inference_mode for real tensors and a no-op for test substitutes."""
    try:
        torch_module = importlib.import_module("torch")
    except ModuleNotFoundError:
        return nullcontext()
    if isinstance(input_ids, torch_module.Tensor):
        return torch_module.inference_mode()
    return nullcontext()


__all__ = [
    "CachedGenerationAdapter",
    "CachedGenerationResult",
    "CachedGenerationStep",
    "GenerationStep",
    "generate_cached",
    "generate_cached_result",
    "generate_naive",
]
