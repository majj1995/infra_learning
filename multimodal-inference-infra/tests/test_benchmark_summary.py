import io
import json

import pytest

from labs.benchmark.schema import (
    RequestObservation,
    read_observations_jsonl,
    write_observations_jsonl,
)
from labs.benchmark.summarize import main, percentile, summarize


def observation(
    request_id: str,
    *,
    output_tokens: int,
    start_ms: float,
    token_times_ms: list[float],
    end_ms: float,
    status: str = "success",
    quality_pass=None,
    quality_rule_id=None,
) -> RequestObservation:
    return RequestObservation(
        request_id=request_id,
        input_tokens=480,
        visual_tokens=384,
        output_tokens=output_tokens,
        start_ms=start_ms,
        first_token_ms=token_times_ms[0] if token_times_ms else None,
        token_times_ms=token_times_ms,
        end_ms=end_ms,
        status=status,
        quality_pass=quality_pass,
        quality_rule_id=quality_rule_id,
        workload_metadata={"backend": "synthetic", "image_count": 1},
    )


def test_request_metrics_use_done_event_and_n_out_minus_one_tpot_denominator():
    record = observation(
        "canonical",
        output_tokens=5,
        start_ms=0,
        token_times_ms=[120, 145, 173, 203, 235],
        end_ms=250,
    )

    assert record.ttft_ms == 120
    assert record.itls_ms == [25, 28, 30, 32]
    assert record.tpot_ms == 28.75
    assert record.e2e_ms == 250


def test_percentile_uses_linear_interpolation_and_validates_inputs():
    values = [10.0, 20.0, 40.0, 80.0]

    assert percentile(values, 0) == 10.0
    assert percentile(values, 0.5) == 30.0
    assert percentile(values, 0.9) == pytest.approx(68.0)
    assert percentile(values, 1) == 80.0
    with pytest.raises(ValueError, match="values must not be empty"):
        percentile([], 0.5)
    with pytest.raises(ValueError, match="q must be between 0 and 1"):
        percentile(values, 1.01)


def test_summary_uses_completion_cohort_for_latency_and_emit_events_for_throughput():
    records = [
        observation(
            "later-completion",
            output_tokens=5,
            start_ms=0,
            token_times_ms=[120, 145, 173, 203, 235],
            end_ms=250,
        ),
        observation(
            "two-token",
            output_tokens=2,
            start_ms=10,
            token_times_ms=[20, 50],
            end_ms=60,
            quality_pass=True,
            quality_rule_id="exact-match-v1",
        ),
        observation(
            "one-token",
            output_tokens=1,
            start_ms=20,
            token_times_ms=[40],
            end_ms=70,
            quality_pass=False,
            quality_rule_id="exact-match-v1",
        ),
        observation(
            "zero-token",
            output_tokens=0,
            start_ms=30,
            token_times_ms=[],
            end_ms=80,
            quality_pass=True,
            quality_rule_id="exact-match-v1",
        ),
        observation(
            "failed",
            output_tokens=2,
            start_ms=40,
            token_times_ms=[80, 100],
            end_ms=110,
            status="failed",
        ),
    ]

    result = summarize(records, window_start_ms=0, window_end_ms=120)

    assert result["request_count"] == 5
    assert result["completion_event_count"] == 4
    assert result["successful_completion_count"] == 3
    assert result["failed_completion_count"] == 1
    assert result["zero_output_completion_count"] == 1
    assert result["single_token_completion_count"] == 1
    assert result["e2e_eligible_count"] == 3
    assert result["ttft_eligible_count"] == 2
    assert result["tpot_eligible_count"] == 1
    assert result["e2e_p50_ms"] == 50
    assert result["e2e_p90_ms"] == 50
    assert result["e2e_p99_ms"] == 50
    assert result["ttft_p50_ms"] == 15
    assert result["ttft_p90_ms"] == 19
    assert result["ttft_p99_ms"] == pytest.approx(19.9)
    assert result["tpot_p50_ms_per_token"] == 30
    assert result["tpot_p90_ms_per_token"] == 30
    assert result["tpot_p99_ms_per_token"] == 30
    assert result["successful_output_token_event_count"] == 4
    assert result["partial_failed_output_token_event_count"] == 2
    assert result["output_throughput_tokens_per_s"] == pytest.approx(4 / 0.120)
    assert result["goodput_completion_count"] == 4
    assert result["goodput_success_count"] == 3
    assert result["quality_evaluation_defined_count"] == 3
    assert result["quality_pass_count"] == 2
    assert result["quality_fail_count"] == 1
    assert result["quality_undefined_count"] == 1
    assert result["quality_rule_defined_count"] == 3
    assert result["goodput_success_and_quality_pass_count"] == 2
    assert result["goodput_ttft_defined_count"] == 3
    assert result["goodput_tpot_defined_count"] == 2
    assert result["failed_e2e_p50_ms"] == 70
    assert result["failed_ttft_p50_ms"] == 40
    assert result["failed_tpot_p50_ms_per_token"] == 20


def test_zero_output_and_single_token_requests_keep_e2e_but_leave_metrics_undefined():
    records = [
        observation(
            "one",
            output_tokens=1,
            start_ms=0,
            token_times_ms=[20],
            end_ms=25,
        ),
        observation(
            "zero",
            output_tokens=0,
            start_ms=0,
            token_times_ms=[],
            end_ms=30,
        ),
    ]

    result = summarize(records, window_start_ms=-1, window_end_ms=30)

    assert result["e2e_eligible_count"] == 2
    assert result["ttft_eligible_count"] == 1
    assert result["tpot_eligible_count"] == 0
    assert result["ttft_p50_ms"] == 20
    assert result["tpot_p50_ms_per_token"] is None
    assert result["goodput_ttft_defined_count"] == 1
    assert result["goodput_tpot_defined_count"] == 0


def test_open_closed_windows_do_not_double_count_boundary_events():
    record = observation(
        "boundary",
        output_tokens=2,
        start_ms=0,
        token_times_ms=[50, 100],
        end_ms=100,
    )

    first = summarize([record], window_start_ms=0, window_end_ms=50)
    second = summarize([record], window_start_ms=50, window_end_ms=100)

    assert first["successful_output_token_event_count"] == 1
    assert first["completion_event_count"] == 0
    assert second["successful_output_token_event_count"] == 1
    assert second["completion_event_count"] == 1


def test_summary_rejects_empty_input_duplicate_ids_and_invalid_window():
    record = observation(
        "same",
        output_tokens=1,
        start_ms=0,
        token_times_ms=[10],
        end_ms=10,
    )

    with pytest.raises(ValueError, match="observations must not be empty"):
        summarize([])
    with pytest.raises(ValueError, match="request_id values must be unique"):
        summarize([record, record])
    with pytest.raises(ValueError, match="window_end_ms must be greater"):
        summarize([record], window_start_ms=10, window_end_ms=10)


def test_summary_rejects_mixed_measurement_planes():
    server_record = observation(
        "server",
        output_tokens=1,
        start_ms=0,
        token_times_ms=[10],
        end_ms=10,
    )
    client_record = RequestObservation(
        request_id="client",
        input_tokens=480,
        visual_tokens=384,
        output_tokens=1,
        start_ms=0,
        first_token_ms=12,
        token_times_ms=[12],
        end_ms=12,
        measurement_plane="client",
    )

    with pytest.raises(ValueError, match="one measurement_plane"):
        summarize([server_record, client_record])


def test_quality_is_three_state_and_missing_jsonl_field_stays_undefined():
    payload = {
        "request_id": "missing-quality",
        "input_tokens": 10,
        "visual_tokens": 0,
        "output_tokens": 1,
        "start_ms": 0,
        "first_token_ms": 5,
        "token_times_ms": [5],
        "end_ms": 6,
    }
    missing = read_observations_jsonl(
        io.StringIO(json.dumps(payload) + "\n")
    )[0]
    explicit_none = RequestObservation.from_dict(
        {**payload, "request_id": "none", "quality_pass": None}
    )
    passed = RequestObservation.from_dict(
        {
            **payload,
            "request_id": "pass",
            "quality_pass": True,
            "quality_rule_id": "task-score-v2",
        }
    )
    failed = RequestObservation.from_dict(
        {
            **payload,
            "request_id": "fail",
            "quality_pass": False,
            "quality_rule_id": "task-score-v2",
        }
    )

    result = summarize(
        [missing, explicit_none, passed, failed],
        window_start_ms=-1,
        window_end_ms=6,
    )

    assert missing.quality_pass is None
    assert missing.quality_rule_id is None
    assert explicit_none.quality_pass is None
    assert passed.quality_pass is True
    assert failed.quality_pass is False
    assert result["quality_evaluation_defined_count"] == 2
    assert result["quality_pass_count"] == 1
    assert result["quality_fail_count"] == 1
    assert result["quality_undefined_count"] == 2
    assert result["quality_rule_defined_count"] == 2
    assert result["goodput_success_and_quality_pass_count"] == 1
    assert result["goodput_success_and_quality_count"] == 1


def test_quality_rejects_non_boolean_non_none_values():
    with pytest.raises(ValueError, match="quality_pass must be true, false, or null"):
        RequestObservation(
            request_id="bad-quality",
            input_tokens=10,
            visual_tokens=0,
            output_tokens=1,
            start_ms=0,
            first_token_ms=5,
            token_times_ms=[5],
            end_ms=6,
            quality_pass="true",
        )


def test_summary_keeps_request_weighted_tpot_separate_from_interval_weighted_itl():
    records = [
        observation(
            "short-output",
            output_tokens=2,
            start_ms=0,
            token_times_ms=[10, 20],
            end_ms=25,
        ),
        observation(
            "long-output",
            output_tokens=4,
            start_ms=0,
            token_times_ms=[10, 20, 40, 70],
            end_ms=80,
        ),
        observation(
            "single-token",
            output_tokens=1,
            start_ms=0,
            token_times_ms=[15],
            end_ms=20,
        ),
        observation(
            "zero-output",
            output_tokens=0,
            start_ms=0,
            token_times_ms=[],
            end_ms=30,
        ),
        observation(
            "failed-output",
            output_tokens=3,
            start_ms=0,
            token_times_ms=[5, 15, 45],
            end_ms=50,
            status="failed",
        ),
    ]

    result = summarize(records, window_start_ms=-1, window_end_ms=100)

    assert result["e2e_eligible_count"] == 4
    assert result["e2e_mean_ms"] == pytest.approx(38.75)
    assert result["ttft_eligible_count"] == 3
    assert result["ttft_mean_ms"] == pytest.approx(35 / 3)
    assert result["ttft_max_ms"] == 15
    assert result["tpot_eligible_count"] == 2
    assert result["tpot_mean_ms_per_token"] == 15
    assert result["itl_eligible_request_count"] == 2
    assert result["itl_interval_count"] == 4
    assert result["itl_mean_ms"] == 17.5
    assert result["itl_p50_ms"] == 15
    assert result["itl_p90_ms"] == pytest.approx(27)
    assert result["itl_p99_ms"] == pytest.approx(29.7)
    assert result["itl_max_ms"] == 30
    assert result["failed_e2e_eligible_count"] == 1
    assert result["failed_e2e_mean_ms"] == 50
    assert result["failed_ttft_eligible_count"] == 1
    assert result["failed_ttft_mean_ms"] == 5
    assert result["failed_ttft_max_ms"] == 5
    assert result["failed_tpot_eligible_count"] == 1
    assert result["failed_tpot_mean_ms_per_token"] == 20
    assert result["failed_itl_eligible_request_count"] == 1
    assert result["failed_itl_interval_count"] == 2
    assert result["failed_itl_mean_ms"] == 20
    assert result["failed_itl_p50_ms"] == 20
    assert result["failed_itl_max_ms"] == 30


def test_jsonl_round_trip_preserves_raw_timestamps_and_workload_metadata():
    record = observation(
        "raw",
        output_tokens=2,
        start_ms=1.5,
        token_times_ms=[4.5, 9.5],
        end_ms=12.5,
        quality_pass=True,
        quality_rule_id="task-score-v2",
    )
    stream = io.StringIO()

    write_observations_jsonl([record], stream)
    stream.seek(0)
    restored = read_observations_jsonl(stream)

    assert restored == [record]
    assert restored[0].token_times_ms == [4.5, 9.5]
    assert restored[0].workload_metadata == {
        "backend": "synthetic",
        "image_count": 1,
    }
    assert restored[0].quality_rule_id == "task-score-v2"


def test_cli_writes_one_jsonl_report_with_summary_and_raw_records(tmp_path):
    record = observation(
        "cli",
        output_tokens=2,
        start_ms=0,
        token_times_ms=[20, 50],
        end_ms=60,
    )
    input_path = tmp_path / "observations.jsonl"
    output_path = tmp_path / "summary.jsonl"
    with input_path.open("w", encoding="utf-8") as stream:
        write_observations_jsonl([record], stream)

    exit_code = main(
        [
            str(input_path),
            "--output",
            str(output_path),
            "--window-start-ms",
            "0",
            "--window-end-ms",
            "60",
        ]
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert payload["summary"]["tpot_p50_ms_per_token"] == 30
    assert payload["observations"][0]["token_times_ms"] == [20, 50]
    assert payload["observations"][0]["workload_metadata"] == {
        "backend": "synthetic",
        "image_count": 1,
    }
