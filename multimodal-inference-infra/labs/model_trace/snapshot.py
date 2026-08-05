"""Small, JSON-safe observations of tensor-like objects.

The module intentionally does not import PyTorch.  Importing the learning lab,
and in particular asking the CLI for help, must work on a machine that has no
model runtime installed.  ``make_snapshot`` consumes the narrow protocol used
by a ``torch.Tensor`` (``shape``, ``dtype``, ``device``, ``detach``, ``cpu``,
``flatten`` and scalar reductions), which also keeps its CPU tests tiny.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any


@dataclass(frozen=True)
class TensorSnapshot:
    """Serializable tensor metadata plus a bounded value sample."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    minimum: float | None
    maximum: float | None
    mean: float | None
    sample: list[float | None]
    non_finite_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping suitable for inclusion in a trace document."""
        return asdict(self)

    def to_json(self) -> str:
        """Render deterministic, standards-compliant JSON on one line."""
        return json.dumps(
            self.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )


def make_snapshot(name: str, tensor: object, max_values: int = 8) -> TensorSnapshot:
    """Copy a bounded observation from a tensor-like object onto the CPU.

    Reduction methods can be unavailable for integer, quantized, sparse or
    backend-specific tensors.  Each failed statistic is represented by
    ``None``; a tracing aid must not change the model execution outcome merely
    because a diagnostic reduction is unsupported.
    """
    if max_values < 0:
        raise ValueError("max_values must be non-negative")
    if not hasattr(tensor, "shape"):
        raise TypeError("tensor must expose a shape")

    observed = _call_if_present(tensor, "detach")
    flattened = _call_if_present(observed, "flatten")
    sample_slice = _slice_prefix(flattened, max_values)
    sample_slice = _call_if_present(sample_slice, "detach")
    sample_slice = _call_if_present(sample_slice, "cpu")
    sample = [_finite_float_or_none(value) for value in _tolist(sample_slice)]

    return TensorSnapshot(
        name=name,
        shape=tuple(int(dimension) for dimension in tensor.shape),
        dtype=str(getattr(tensor, "dtype", "unknown")),
        device=str(getattr(tensor, "device", "unknown")),
        minimum=_safe_statistic(observed, "min"),
        maximum=_safe_statistic(observed, "max"),
        mean=_safe_statistic(observed, "mean"),
        sample=sample,
        non_finite_count=_safe_non_finite_count(observed),
    )


def _call_if_present(value: object, method_name: str) -> object:
    method = getattr(value, method_name, None)
    return method() if callable(method) else value


def _tolist(value: object) -> list[Any]:
    tolist = getattr(value, "tolist", None)
    if not callable(tolist):
        return []
    result = tolist()
    return result if isinstance(result, list) else [result]


def _slice_prefix(value: object, length: int) -> object | None:
    """Slice on the source device; unsupported slicing yields no sample."""
    try:
        return value[:length]  # type: ignore[index]
    except (AttributeError, IndexError, RuntimeError, TypeError):
        return None


def _safe_statistic(tensor: object, method_name: str) -> float | None:
    try:
        numel = getattr(tensor, "numel", None)
        if callable(numel) and int(numel()) == 0:
            return None
        method = getattr(tensor, method_name)
        value = method()
        return _scalar_float_or_none(value)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _safe_non_finite_count(tensor: object) -> int | None:
    """Count non-finite values on-device and transfer only the count scalar."""
    try:
        finite = tensor.isfinite()
        non_finite = finite.logical_not()
        count = _scalar_float_or_none(non_finite.sum())
        return None if count is None else int(count)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _scalar_float_or_none(value: object) -> float | None:
    value = _call_if_present(value, "detach")
    value = _call_if_present(value, "cpu")
    item = getattr(value, "item", None)
    scalar = item() if callable(item) else value
    return _finite_float_or_none(scalar)


def _finite_float_or_none(value: object) -> float | None:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


__all__ = ["TensorSnapshot", "make_snapshot"]
