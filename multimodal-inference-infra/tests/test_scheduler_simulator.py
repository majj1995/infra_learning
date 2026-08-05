import json
from collections import Counter, defaultdict
from dataclasses import fields

import pytest

from labs.scheduling_simulator.simulator import (
    RequestSpec,
    TimelineEvent,
    simulate_continuous_batch,
    simulate_static_batch,
    timeline_to_json,
)


SIMULATORS = (simulate_static_batch, simulate_continuous_batch)


def _scheduled_by_step(events):
    totals = defaultdict(int)
    for event in events:
        totals[event.step] += event.scheduled_tokens
    return totals


def _scheduled_by_request_and_phase(events):
    totals = Counter()
    for event in events:
        totals[(event.request_id, event.phase)] += event.scheduled_tokens
    return totals


def test_public_trace_dataclasses_have_stable_learning_fields():
    assert [field.name for field in fields(RequestSpec)] == [
        "request_id",
        "arrival_step",
        "prompt_tokens",
        "output_tokens",
    ]
    assert [field.name for field in fields(TimelineEvent)] == [
        "step",
        "request_id",
        "phase",
        "scheduled_tokens",
    ]


@pytest.mark.parametrize("simulate", SIMULATORS)
def test_each_step_respects_the_global_token_budget(simulate):
    """A per-request budget would let a step exceed the shared device budget."""
    requests = [
        RequestSpec("a", arrival_step=0, prompt_tokens=7, output_tokens=3),
        RequestSpec("b", arrival_step=0, prompt_tokens=5, output_tokens=2),
        RequestSpec("c", arrival_step=1, prompt_tokens=2, output_tokens=4),
    ]

    events = simulate(requests, token_budget=4)

    assert events
    assert all(total <= 4 for total in _scheduled_by_step(events).values())


@pytest.mark.parametrize("simulate", SIMULATORS)
def test_requests_are_never_scheduled_before_arrival(simulate):
    """Treating future requests as queued at step zero must fail."""
    requests = [
        RequestSpec("now", arrival_step=0, prompt_tokens=1, output_tokens=1),
        RequestSpec("later", arrival_step=4, prompt_tokens=1, output_tokens=1),
    ]

    events = simulate(requests, token_budget=2)

    arrivals = {request.request_id: request.arrival_step for request in requests}
    assert all(event.step >= arrivals[event.request_id] for event in events)
    assert min(event.step for event in events if event.request_id == "later") == 4


@pytest.mark.parametrize("simulate", SIMULATORS)
def test_completed_requests_disappear_from_later_steps(simulate):
    """Leaving completed rows in the batch would schedule duplicate tokens."""
    requests = [
        RequestSpec("short", arrival_step=0, prompt_tokens=1, output_tokens=1),
        RequestSpec("long", arrival_step=0, prompt_tokens=4, output_tokens=4),
    ]

    events = simulate(requests, token_budget=2)

    last_short_step = max(event.step for event in events if event.request_id == "short")
    assert any(event.step > last_short_step for event in events)
    assert all(
        event.request_id != "short"
        for event in events
        if event.step > last_short_step
    )


def test_continuous_batch_admits_a_short_request_while_long_request_is_active():
    """Locking the active cohort until the long request finishes must fail."""
    requests = [
        RequestSpec("long", arrival_step=0, prompt_tokens=8, output_tokens=4),
        RequestSpec("short", arrival_step=1, prompt_tokens=1, output_tokens=1),
    ]

    continuous = simulate_continuous_batch(requests, token_budget=2)
    static = simulate_static_batch(requests, token_budget=2)

    continuous_short_first = min(
        event.step for event in continuous if event.request_id == "short"
    )
    continuous_long_last = max(
        event.step for event in continuous if event.request_id == "long"
    )
    static_short_first = min(event.step for event in static if event.request_id == "short")
    static_long_last = max(event.step for event in static if event.request_id == "long")

    assert continuous_short_first == 1 < continuous_long_last
    assert static_short_first == 7 > static_long_last == 6
    assert not any(
        event.request_id == "short" and event.phase == "decode"
        for event in continuous + static
    )


@pytest.mark.parametrize("simulate", SIMULATORS)
def test_every_required_model_input_executes_exactly_once(simulate):
    """Dropping or repeating model-input work must change the phase totals."""
    requests = [
        RequestSpec("a", arrival_step=0, prompt_tokens=3, output_tokens=2),
        RequestSpec("b", arrival_step=2, prompt_tokens=1, output_tokens=3),
        RequestSpec("empty", arrival_step=3, prompt_tokens=0, output_tokens=0),
    ]

    totals = _scheduled_by_request_and_phase(simulate(requests, token_budget=2))

    assert totals == Counter(
        {
            ("a", "prefill"): 3,
            ("a", "decode"): 1,
            ("b", "prefill"): 1,
            ("b", "decode"): 2,
        }
    )


@pytest.mark.parametrize("simulate", SIMULATORS)
def test_one_output_token_is_produced_by_prefill_without_a_decode_input(simulate):
    """Counting the first business output as Decode would add one model forward."""
    events = simulate(
        [RequestSpec("one", arrival_step=0, prompt_tokens=2, output_tokens=1)],
        token_budget=2,
    )

    assert events == [TimelineEvent(0, "one", "prefill", 2)]


@pytest.mark.parametrize("simulate", SIMULATORS)
def test_zero_output_budget_skips_prompt_forward(simulate):
    """A request for no business output must not execute an unused Prefill."""
    events = simulate(
        [RequestSpec("zero", arrival_step=0, prompt_tokens=3, output_tokens=0)],
        token_budget=2,
    )

    assert events == []


def test_timeline_json_is_deterministic_and_machine_readable():
    events = simulate_continuous_batch(
        [RequestSpec("r", arrival_step=0, prompt_tokens=2, output_tokens=1)],
        token_budget=2,
    )

    payload = timeline_to_json(events)

    assert json.loads(payload) == [
        {"step": 0, "request_id": "r", "phase": "prefill", "scheduled_tokens": 2},
    ]
    assert payload.endswith("\n")


@pytest.mark.parametrize("simulate", SIMULATORS)
def test_invalid_workload_is_rejected_before_scheduling(simulate):
    with pytest.raises(ValueError, match="token_budget"):
        simulate([], token_budget=0)
    with pytest.raises(ValueError, match="unique"):
        simulate(
            [
                RequestSpec("same", 0, 1, 1),
                RequestSpec("same", 1, 1, 1),
            ],
            token_budget=1,
        )
    with pytest.raises(ValueError, match="non-negative"):
        simulate([RequestSpec("bad", -1, 1, 1)], token_budget=1)
    for output_tokens in (1, 3):
        with pytest.raises(ValueError, match="positive output_tokens requires prompt_tokens"):
            simulate(
                [RequestSpec("no-model-input", 0, 0, output_tokens)],
                token_budget=1,
            )
