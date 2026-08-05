"""Pure benchmark summaries and an API-neutral JSONL command line interface."""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Optional, Sequence, TextIO

from labs.benchmark.schema import RequestObservation, read_observations_jsonl


PERCENTILES = (0.50, 0.90, 0.99)


def percentile(values: list[float], q: float) -> float:
    """Return the linearly interpolated quantile at ``q`` in ``[0, 1]``."""
    if not values:
        raise ValueError("values must not be empty")
    if not isinstance(q, (int, float)) or isinstance(q, bool) or not 0 <= q <= 1:
        raise ValueError("q must be between 0 and 1")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        for value in values
    ):
        raise ValueError("values must contain only finite numbers")

    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * float(q)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    weight = position - lower_index
    return ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * weight


def summarize(
    observations: list[RequestObservation],
    *,
    window_start_ms: Optional[float] = None,
    window_end_ms: Optional[float] = None,
) -> dict[str, Optional[float]]:
    """Summarize one open-closed completion/emit event window.

    Unqualified latency percentiles use successful requests whose explicit
    ``end_ms`` is in ``(window_start_ms, window_end_ms]``. Output throughput
    counts successful token events in that same wall-clock window, whether a
    request started before it or completed after it. Goodput fields are the
    strict-window inputs needed to apply a separately declared SLO.
    """
    if not observations:
        raise ValueError("observations must not be empty")
    request_ids = [observation.request_id for observation in observations]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("request_id values must be unique")
    measurement_planes = {
        observation.measurement_plane for observation in observations
    }
    if len(measurement_planes) != 1:
        raise ValueError("observations must use one measurement_plane")

    start_ms, end_ms = _resolve_window(
        observations, window_start_ms=window_start_ms, window_end_ms=window_end_ms
    )
    duration_s = (end_ms - start_ms) / 1000.0
    completed = [
        observation
        for observation in observations
        if _in_open_closed_window(observation.end_ms, start_ms, end_ms)
    ]
    successful = [observation for observation in completed if observation.status == "success"]

    e2e_values = [observation.e2e_ms for observation in successful]
    ttft_values = [
        observation.ttft_ms
        for observation in successful
        if observation.ttft_ms is not None
    ]
    tpot_values = [
        observation.tpot_ms
        for observation in successful
        if observation.tpot_ms is not None
    ]

    successful_output_events = sum(
        1
        for observation in observations
        if observation.status == "success"
        for timestamp in observation.token_times_ms
        if _in_open_closed_window(timestamp, start_ms, end_ms)
    )
    partial_failed_output_events = sum(
        1
        for observation in observations
        if observation.status != "success"
        for timestamp in observation.token_times_ms
        if _in_open_closed_window(timestamp, start_ms, end_ms)
    )

    result: dict[str, Optional[float]] = {
        "request_count": len(observations),
        "window_start_ms": start_ms,
        "window_end_ms": end_ms,
        "window_duration_ms": end_ms - start_ms,
        "completion_event_count": len(completed),
        "successful_completion_count": len(successful),
        "failed_completion_count": _status_count(completed, "failed"),
        "cancelled_completion_count": _status_count(completed, "cancelled"),
        "timeout_completion_count": _status_count(completed, "timeout"),
        "zero_output_completion_count": sum(
            observation.output_tokens == 0 for observation in completed
        ),
        "single_token_completion_count": sum(
            observation.output_tokens == 1 for observation in completed
        ),
        "e2e_eligible_count": len(e2e_values),
        "ttft_eligible_count": len(ttft_values),
        "tpot_eligible_count": len(tpot_values),
        "successful_output_token_event_count": successful_output_events,
        "partial_failed_output_token_event_count": partial_failed_output_events,
        "request_throughput_requests_per_s": len(successful) / duration_s,
        "output_throughput_tokens_per_s": successful_output_events / duration_s,
        "goodput_completion_count": len(completed),
        "goodput_success_count": len(successful),
        "goodput_success_and_quality_count": sum(
            observation.status == "success" and observation.quality_pass
            for observation in completed
        ),
        "goodput_e2e_defined_count": len(completed),
        "goodput_ttft_defined_count": sum(
            observation.ttft_ms is not None for observation in completed
        ),
        "goodput_tpot_defined_count": sum(
            observation.tpot_ms is not None for observation in completed
        ),
    }
    _add_percentiles(result, "e2e", e2e_values, unit_suffix="ms")
    _add_percentiles(result, "ttft", ttft_values, unit_suffix="ms")
    _add_percentiles(result, "tpot", tpot_values, unit_suffix="ms_per_token")

    for status in ("failed", "cancelled", "timeout"):
        status_observations = [
            observation for observation in completed if observation.status == status
        ]
        _add_percentiles(
            result,
            f"{status}_e2e",
            [observation.e2e_ms for observation in status_observations],
            unit_suffix="ms",
        )
        _add_percentiles(
            result,
            f"{status}_ttft",
            [
                observation.ttft_ms
                for observation in status_observations
                if observation.ttft_ms is not None
            ],
            unit_suffix="ms",
        )
        _add_percentiles(
            result,
            f"{status}_tpot",
            [
                observation.tpot_ms
                for observation in status_observations
                if observation.tpot_ms is not None
            ],
            unit_suffix="ms_per_token",
        )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Read observation JSONL and write one JSONL report object."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", default="-", help="observation JSONL path, or - for stdin"
    )
    parser.add_argument(
        "--output", default="-", help="summary JSONL path, or - for stdout"
    )
    parser.add_argument("--window-start-ms", type=float)
    parser.add_argument("--window-end-ms", type=float)
    args = parser.parse_args(argv)

    input_stream, close_input = _open_text(args.input, "r", sys.stdin)
    try:
        observations = read_observations_jsonl(input_stream)
    finally:
        if close_input:
            input_stream.close()

    report = {
        "summary": summarize(
            observations,
            window_start_ms=args.window_start_ms,
            window_end_ms=args.window_end_ms,
        ),
        "observations": [observation.to_dict() for observation in observations],
    }
    output_stream, close_output = _open_text(args.output, "w", sys.stdout)
    try:
        output_stream.write(
            json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
        output_stream.write("\n")
    finally:
        if close_output:
            output_stream.close()
    return 0


def _resolve_window(
    observations: list[RequestObservation],
    *,
    window_start_ms: Optional[float],
    window_end_ms: Optional[float],
) -> tuple[float, float]:
    if (window_start_ms is None) != (window_end_ms is None):
        raise ValueError("window_start_ms and window_end_ms must be provided together")
    if window_start_ms is None:
        window_start_ms = min(observation.start_ms for observation in observations)
        window_end_ms = max(observation.end_ms for observation in observations)
    assert window_end_ms is not None
    if not math.isfinite(window_start_ms) or not math.isfinite(window_end_ms):
        raise ValueError("window boundaries must be finite")
    if window_end_ms <= window_start_ms:
        raise ValueError("window_end_ms must be greater than window_start_ms")
    return float(window_start_ms), float(window_end_ms)


def _in_open_closed_window(timestamp: float, start_ms: float, end_ms: float) -> bool:
    return start_ms < timestamp <= end_ms


def _status_count(observations: list[RequestObservation], status: str) -> int:
    return sum(observation.status == status for observation in observations)


def _add_percentiles(
    result: dict[str, Optional[float]],
    prefix: str,
    values: list[float],
    *,
    unit_suffix: str,
) -> None:
    for q in PERCENTILES:
        percentile_label = int(q * 100)
        key = f"{prefix}_p{percentile_label}_{unit_suffix}"
        result[key] = percentile(values, q) if values else None


def _open_text(path: str, mode: str, standard_stream: TextIO) -> tuple[TextIO, bool]:
    if path == "-":
        return standard_stream, False
    return Path(path).open(mode, encoding="utf-8"), True


if __name__ == "__main__":
    raise SystemExit(main())
