"""Raw request observations shared by GPU and NPU benchmark analysis."""

from dataclasses import dataclass, field
import json
import math
from typing import Any, Iterable, Optional, TextIO


TERMINAL_STATUSES = frozenset({"success", "failed", "cancelled", "timeout"})


@dataclass(frozen=True)
class RequestObservation:
    """One request's same-plane monotonic timestamps and workload identity.

    ``end_ms`` is the explicit protocol terminal event, not an alias for the
    final token timestamp. ``first_token_ms`` is ``None`` when no token was
    emitted. ``quality_pass`` is deliberately three-state: ``True`` and
    ``False`` are evaluated outcomes, while ``None`` means no quality result
    exists. ``quality_rule_id`` preserves the identity of the declared rule.
    Optional fields keep the schema independent of any HTTP, RPC, or
    serving-engine response type.
    """

    request_id: str
    input_tokens: int
    visual_tokens: int
    output_tokens: int
    start_ms: float
    first_token_ms: Optional[float]
    token_times_ms: list[float]
    end_ms: float
    status: str = "success"
    quality_pass: Optional[bool] = None
    quality_rule_id: Optional[str] = None
    workload_metadata: dict[str, Any] = field(default_factory=dict)
    measurement_plane: str = "server"
    error_type: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        for name in ("input_tokens", "visual_tokens", "output_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.visual_tokens > self.input_tokens:
            raise ValueError("visual_tokens must not exceed input_tokens")
        if self.status not in TERMINAL_STATUSES:
            allowed = ", ".join(sorted(TERMINAL_STATUSES))
            raise ValueError(f"status must be one of: {allowed}")
        if self.quality_pass is not None and not isinstance(self.quality_pass, bool):
            raise ValueError("quality_pass must be true, false, or null")
        if self.quality_rule_id is not None and (
            not isinstance(self.quality_rule_id, str)
            or not self.quality_rule_id.strip()
        ):
            raise ValueError("quality_rule_id must be a non-empty string or null")
        if not isinstance(self.measurement_plane, str) or not self.measurement_plane.strip():
            raise ValueError("measurement_plane must be a non-empty string")
        if not isinstance(self.workload_metadata, dict):
            raise ValueError("workload_metadata must be an object")

        token_times = list(self.token_times_ms)
        object.__setattr__(self, "token_times_ms", token_times)
        object.__setattr__(self, "workload_metadata", dict(self.workload_metadata))
        if len(token_times) != self.output_tokens:
            raise ValueError("output_tokens must equal len(token_times_ms)")

        for name in ("start_ms", "end_ms"):
            _require_finite_timestamp(name, getattr(self, name))
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        for index, timestamp in enumerate(token_times):
            _require_finite_timestamp(f"token_times_ms[{index}]", timestamp)
        if any(later < earlier for earlier, later in zip(token_times, token_times[1:])):
            raise ValueError("token_times_ms must be non-decreasing")

        if self.output_tokens == 0:
            if self.first_token_ms is not None:
                raise ValueError("first_token_ms must be None when output_tokens is zero")
            return

        _require_finite_timestamp("first_token_ms", self.first_token_ms)
        assert self.first_token_ms is not None
        if not math.isclose(self.first_token_ms, token_times[0], rel_tol=0, abs_tol=1e-9):
            raise ValueError("first_token_ms must equal token_times_ms[0]")
        if self.first_token_ms < self.start_ms:
            raise ValueError("first_token_ms must not precede start_ms")
        if token_times[-1] > self.end_ms:
            raise ValueError("token timestamps must not follow end_ms")

    @property
    def e2e_ms(self) -> float:
        """Protocol-terminal latency for every terminal request."""
        return self.end_ms - self.start_ms

    @property
    def ttft_ms(self) -> Optional[float]:
        """Time to first token, undefined for zero-output requests."""
        if self.first_token_ms is None:
            return None
        return self.first_token_ms - self.start_ms

    @property
    def itls_ms(self) -> list[float]:
        """Token-event intervals after the first output token."""
        return [
            later - earlier
            for earlier, later in zip(self.token_times_ms, self.token_times_ms[1:])
        ]

    @property
    def tpot_ms(self) -> Optional[float]:
        """Per-request mean post-first-token interval using ``N_out - 1``."""
        if self.output_tokens < 2:
            return None
        return (self.token_times_ms[-1] - self.token_times_ms[0]) / (
            self.output_tokens - 1
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record without changing raw timestamps."""
        return {
            "request_id": self.request_id,
            "input_tokens": self.input_tokens,
            "visual_tokens": self.visual_tokens,
            "output_tokens": self.output_tokens,
            "start_ms": self.start_ms,
            "first_token_ms": self.first_token_ms,
            "token_times_ms": list(self.token_times_ms),
            "end_ms": self.end_ms,
            "status": self.status,
            "quality_pass": self.quality_pass,
            "quality_rule_id": self.quality_rule_id,
            "workload_metadata": dict(self.workload_metadata),
            "measurement_plane": self.measurement_plane,
            "error_type": self.error_type,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RequestObservation":
        """Build an observation from the API-neutral JSON object schema."""
        if not isinstance(payload, dict):
            raise ValueError("observation must be a JSON object")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise ValueError(f"invalid observation fields: {exc}") from exc


def read_observations_jsonl(stream: TextIO) -> list[RequestObservation]:
    """Read one observation object per non-empty JSONL line."""
    observations: list[RequestObservation] = []
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            observations.append(RequestObservation.from_dict(payload))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid observation at JSONL line {line_number}: {exc}") from exc
    return observations


def write_observations_jsonl(
    observations: Iterable[RequestObservation], stream: TextIO
) -> None:
    """Write raw observations as deterministic, standards-compliant JSONL."""
    for observation in observations:
        stream.write(
            json.dumps(
                observation.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
        stream.write("\n")


def _require_finite_timestamp(name: str, value: object) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite timestamp")
