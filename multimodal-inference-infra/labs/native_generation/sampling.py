"""Explicit next-token selection policies, import-safe without PyTorch."""

from __future__ import annotations

import importlib
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def greedy_token(logits: "torch.Tensor") -> "torch.Tensor":
    """Select one vocabulary ID per leading-position row using argmax."""
    return logits.argmax(dim=-1)


def sample_token(
    logits: "torch.Tensor",
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    generator: "torch.Generator",
) -> "torch.Tensor":
    """Sample one ID per logits row after temperature, top-k and top-p.

    PyTorch is loaded only when this runtime path is used.  Keeping it out of
    module import lets readers inspect the lab and run the pure policy tests on
    machines without the optional model runtime.
    """
    _validate_sampling_controls(temperature, top_k, top_p)
    try:
        torch_module = importlib.import_module("torch")
    except ModuleNotFoundError as error:
        raise RuntimeError("sample_token requires PyTorch at execution time") from error

    filtered = logits / temperature
    vocabulary_size = int(filtered.shape[-1])
    if vocabulary_size <= 0:
        raise ValueError("logits vocabulary axis must be non-empty")

    if top_k is not None:
        effective_k = min(top_k, vocabulary_size)
        threshold = torch_module.topk(filtered, effective_k, dim=-1).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch_module.sort(filtered, descending=True, dim=-1)
        cumulative = torch_module.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # ``>=`` makes the kept prefix the smallest one whose probability mass
        # reaches the contract threshold.  The right shift always keeps the
        # crossing token itself and removes every later token.
        sorted_remove = cumulative >= top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = torch_module.zeros_like(sorted_remove, dtype=torch_module.bool).scatter(
            dim=-1, index=sorted_indices, src=sorted_remove
        )
        filtered = filtered.masked_fill(remove, float("-inf"))

    probabilities = torch_module.softmax(filtered, dim=-1)
    leading_shape = tuple(int(size) for size in probabilities.shape[:-1])
    flat = probabilities.reshape(-1, vocabulary_size)
    selected = torch_module.multinomial(flat, 1, generator=generator)
    return selected.reshape(leading_shape)


def _sampling_probabilities(
    logit_rows: list[list[float]],
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> list[list[float]]:
    """Dependency-free reference math used when a CPU Torch runtime is absent."""
    _validate_sampling_controls(temperature, top_k, top_p)
    if not logit_rows or any(not row for row in logit_rows):
        raise ValueError("logit_rows and each vocabulary row must be non-empty")
    vocabulary_size = len(logit_rows[0])
    if any(len(row) != vocabulary_size for row in logit_rows):
        raise ValueError("all logits rows must have the same vocabulary size")

    probability_rows: list[list[float]] = []
    for source_row in logit_rows:
        row = [float(value) / temperature for value in source_row]
        if not all(math.isfinite(value) for value in row):
            raise ValueError("logits must be finite")

        retained = set(range(vocabulary_size))
        if top_k is not None:
            effective_k = min(top_k, vocabulary_size)
            threshold = sorted(row, reverse=True)[effective_k - 1]
            retained &= {index for index, value in enumerate(row) if value >= threshold}

        active_values = [row[index] for index in retained]
        maximum = max(active_values)
        unnormalised = [
            math.exp(value - maximum) if index in retained else 0.0
            for index, value in enumerate(row)
        ]

        if top_p is not None and top_p < 1.0:
            total = sum(unnormalised)
            ranked = sorted(retained, key=unnormalised.__getitem__, reverse=True)
            nucleus: set[int] = set()
            cumulative = 0.0
            for index in ranked:
                nucleus.add(index)
                cumulative += unnormalised[index] / total
                if cumulative >= top_p:
                    break
            unnormalised = [
                value if index in nucleus else 0.0
                for index, value in enumerate(unnormalised)
            ]

        normaliser = sum(unnormalised)
        probability_rows.append([value / normaliser for value in unnormalised])
    return probability_rows


def _sample_token_rows(
    logit_rows: list[list[float]],
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    generator: Any,
) -> list[int]:
    """Sample dependency-free rows with an explicit ``random()`` generator."""
    probabilities = _sampling_probabilities(logit_rows, temperature, top_k, top_p)
    selected: list[int] = []
    for row in probabilities:
        draw = float(generator.random())
        cumulative = 0.0
        choice = len(row) - 1
        for index, probability in enumerate(row):
            cumulative += probability
            if draw < cumulative:
                choice = index
                break
        selected.append(choice)
    return selected


def _validate_sampling_controls(
    temperature: float, top_k: int | None, top_p: float | None
) -> None:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when provided")
    if top_p is not None and (not math.isfinite(top_p) or not 0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1] when provided")


__all__ = ["greedy_token", "sample_token"]
