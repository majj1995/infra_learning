"""A pure, educational model of static and continuous batching pressure.

The simulator has no model kernels, KV allocator, preemption, prefix cache, or
device runtime.  It deliberately does **not** reproduce the scheduler of any
vLLM release.  Its only purpose is to make admission and token-budget
invariants visible as a deterministic JSON timeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class RequestSpec:
    """Business sizes; positive output requires a non-empty model input."""

    request_id: str
    arrival_step: int
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class TimelineEvent:
    step: int
    request_id: str
    phase: str
    scheduled_tokens: int


@dataclass
class _RequestState:
    spec: RequestSpec
    input_order: int
    prompt_remaining: int
    output_remaining: int

    @classmethod
    def from_spec(cls, spec: RequestSpec, input_order: int) -> "_RequestState":
        # A non-empty generation Prefill produces the first business output
        # from its last-position logits. Each later output needs one Decode
        # model input: the previously sampled token. The final sampled token is
        # emitted but is not written back to KV after the request completes.
        prompt_work = spec.prompt_tokens if spec.output_tokens > 0 else 0
        decode_inputs = max(spec.output_tokens - 1, 0)
        return cls(spec, input_order, prompt_work, decode_inputs)

    @property
    def is_complete(self) -> bool:
        return self.prompt_remaining == 0 and self.output_remaining == 0


def simulate_static_batch(
    requests: list[RequestSpec], token_budget: int
) -> list[TimelineEvent]:
    """Run fixed cohorts; arrivals wait until the active cohort is complete."""
    return _simulate(requests, token_budget, continuous=False)


def simulate_continuous_batch(
    requests: list[RequestSpec], token_budget: int
) -> list[TimelineEvent]:
    """Re-admit arrived requests at every iteration boundary."""
    return _simulate(requests, token_budget, continuous=True)


def timeline_to_json(events: Iterable[TimelineEvent]) -> str:
    """Serialize timeline events as stable, indented JSON with a final newline."""
    return json.dumps(
        [asdict(event) for event in events],
        ensure_ascii=False,
        indent=2,
    ) + "\n"


def _simulate(
    requests: Sequence[RequestSpec], token_budget: int, *, continuous: bool
) -> list[TimelineEvent]:
    states = _validated_states(requests, token_budget)
    pending = list(states)
    active: list[_RequestState] = []
    events: list[TimelineEvent] = []
    step = 0

    while pending or active:
        if not active and pending and pending[0].spec.arrival_step > step:
            step = pending[0].spec.arrival_step

        if continuous or not active:
            arrived = [state for state in pending if state.spec.arrival_step <= step]
            if arrived:
                active.extend(arrived)
                arrived_ids = {id(state) for state in arrived}
                pending = [state for state in pending if id(state) not in arrived_ids]

        active = [state for state in active if not state.is_complete]
        if not active:
            continue

        budget_left = token_budget
        scheduled: dict[tuple[str, str], int] = {}

        # Decode has an autoregressive dependency, so this model schedules at
        # most one output token per request in one forward iteration.
        for state in active:
            if budget_left == 0:
                break
            if state.prompt_remaining == 0 and state.output_remaining > 0:
                state.output_remaining -= 1
                budget_left -= 1
                scheduled[(state.spec.request_id, "decode")] = 1

        # Prefill tokens have no dependency within a prompt. Split the
        # remaining global budget fairly, reusing slack from short prompts.
        prefill_states = [state for state in active if state.prompt_remaining > 0]
        while budget_left and prefill_states:
            base, extra = divmod(budget_left, len(prefill_states))
            consumed = 0
            for index, state in enumerate(prefill_states):
                allowance = base + (1 if index < extra else 0)
                grant = min(state.prompt_remaining, allowance)
                if grant == 0:
                    continue
                state.prompt_remaining -= grant
                consumed += grant
                key = (state.spec.request_id, "prefill")
                scheduled[key] = scheduled.get(key, 0) + grant
            budget_left -= consumed
            prefill_states = [
                state for state in prefill_states if state.prompt_remaining > 0
            ]
            if consumed == 0:
                break

        for state in active:
            for phase in ("decode", "prefill"):
                count = scheduled.get((state.spec.request_id, phase), 0)
                if count:
                    events.append(
                        TimelineEvent(
                            step=step,
                            request_id=state.spec.request_id,
                            phase=phase,
                            scheduled_tokens=count,
                        )
                    )

        active = [state for state in active if not state.is_complete]
        step += 1

    return events


def _validated_states(
    requests: Sequence[RequestSpec], token_budget: int
) -> list[_RequestState]:
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
        raise ValueError("token_budget must be a positive integer")

    seen: set[str] = set()
    states: list[_RequestState] = []
    for index, request in enumerate(requests):
        if not isinstance(request, RequestSpec):
            raise TypeError("requests must contain RequestSpec values")
        if not request.request_id:
            raise ValueError("request_id must be non-empty")
        if request.request_id in seen:
            raise ValueError("request_id values must be unique")
        seen.add(request.request_id)
        counts = (request.arrival_step, request.prompt_tokens, request.output_tokens)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in counts):
            raise ValueError("arrival and token counts must be non-negative integers")
        if any(value < 0 for value in counts):
            raise ValueError("arrival and token counts must be non-negative integers")
        if request.output_tokens > 0 and request.prompt_tokens == 0:
            raise ValueError("positive output_tokens requires prompt_tokens > 0")
        states.append(_RequestState.from_spec(request, index))

    return sorted(states, key=lambda state: (state.spec.arrival_step, state.input_order))


def _parse_requests(path: str) -> list[RequestSpec]:
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    payload = json.loads(text)
    if not isinstance(payload, list):
        raise ValueError("request JSON must be an array")
    return [RequestSpec(**item) for item in payload]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests_json", help="JSON array file, or - for stdin")
    parser.add_argument("--mode", choices=("static", "continuous"), default="continuous")
    parser.add_argument("--token-budget", type=int, required=True)
    args = parser.parse_args(argv)
    requests = _parse_requests(args.requests_json)
    simulate = (
        simulate_static_batch if args.mode == "static" else simulate_continuous_batch
    )
    sys.stdout.write(timeline_to_json(simulate(requests, args.token_budget)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
