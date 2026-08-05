"""Qwen2.5-VL-only adapter for the explicit cached generation loop.

The module is import-safe without PyTorch, Transformers, model weights, or an
accelerator. It intentionally does not claim compatibility with other Qwen
model families or Transformers revisions.
"""

from __future__ import annotations

from typing import Any, Mapping


_VISUAL_INPUT_NAMES = frozenset(
    {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "mm_token_type_ids",
        "second_per_grid_ts",
    }
)
_ROPE_INPUT_NAMES = (
    "image_grid_thw",
    "video_grid_thw",
    "mm_token_type_ids",
    "second_per_grid_ts",
)


class Qwen25VLCachedAdapter:
    """Prepare exact Prefill/Decode kwargs for Transformers Qwen2.5-VL."""

    def __init__(self, model: object, processor_inputs: Mapping[str, Any]):
        model_type = getattr(getattr(model, "config", None), "model_type", None)
        if model_type != "qwen2_5_vl":
            raise ValueError(
                "Qwen25VLCachedAdapter supports only model_type='qwen2_5_vl', "
                f"got {model_type!r}"
            )
        required = {
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
        }
        missing = sorted(required - set(processor_inputs))
        if missing:
            raise ValueError("Qwen2.5-VL processor inputs missing: " + ", ".join(missing))
        self.model = model
        self.processor_inputs = dict(processor_inputs)
        self.rope_deltas: object | None = None

    def prepare_inputs(
        self,
        *,
        phase: str,
        input_ids: object,
        attention_mask: object,
        cache_position: object,
        past_key_values: object | None,
    ) -> dict[str, Any]:
        common: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "use_cache": True,
            "return_dict": True,
            "logits_to_keep": 1,
        }
        if phase == "prefill":
            position_ids, rope_deltas = self._prefill_positions(input_ids, attention_mask)
            self.rope_deltas = rope_deltas
            common.update(
                {
                    name: value
                    for name, value in self.processor_inputs.items()
                    if name not in {"input_ids", "attention_mask"}
                }
            )
            common.update({"position_ids": position_ids, "rope_deltas": rope_deltas})
            return common
        if phase != "decode":
            raise ValueError(f"unknown generation phase: {phase!r}")
        if past_key_values is None:
            raise RuntimeError("Qwen2.5-VL Decode requires past_key_values")
        if self.rope_deltas is None:
            raise RuntimeError("Qwen2.5-VL Decode requires Prefill rope_deltas")
        common.update(
            {
                "position_ids": self._decode_positions(
                    cache_position, int(input_ids.shape[0])
                ),
                "rope_deltas": self.rope_deltas,
            }
        )
        if _VISUAL_INPUT_NAMES & common.keys():
            raise RuntimeError("visual processor inputs must not enter Qwen2.5-VL Decode")
        return common

    def observe_outputs(self, *, phase: str, outputs: object) -> None:
        returned = getattr(outputs, "rope_deltas", None)
        if returned is not None:
            self.rope_deltas = returned

    def _prefill_positions(
        self, input_ids: object, attention_mask: object
    ) -> tuple[object, object]:
        core = getattr(self.model, "model", None)
        get_rope_index = getattr(core, "get_rope_index", None)
        if not callable(get_rope_index):
            raise TypeError("pinned Qwen2.5-VL model must expose model.get_rope_index")
        rope_kwargs = {
            name: self.processor_inputs[name]
            for name in _ROPE_INPUT_NAMES
            if name in self.processor_inputs
        }
        return get_rope_index(input_ids, attention_mask=attention_mask, **rope_kwargs)

    def _decode_positions(self, cache_position: object, batch_size: int) -> object:
        base = cache_position.reshape(1, 1, -1).expand(3, batch_size, -1)
        delta = self.rope_deltas.reshape(1, batch_size, 1)
        return base + delta


__all__ = ["Qwen25VLCachedAdapter"]
