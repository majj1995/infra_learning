"""The single deterministic image-and-text request reused throughout the guide."""

from dataclasses import dataclass
from pathlib import Path


CANONICAL_PROMPT = (
    "Describe the scene deterministically: list the count, color, and shape of "
    "each geometric object, then read the printed label exactly."
)
CANONICAL_SEED = 7
CANONICAL_MAX_NEW_TOKENS = 32
DECODING_STRATEGY = "greedy"


@dataclass(frozen=True)
class CanonicalRequest:
    """Inputs and fixed decoding controls for the guide's shared VLM scene.

    Decoding is greedy (``do_sample=False`` in compatible runtimes), so the
    seed is recorded for reproducible surrounding execution rather than used
    as a sampling parameter.
    """

    image_path: Path
    prompt: str
    seed: int
    max_new_tokens: int


def load_canonical_request(root: Path) -> CanonicalRequest:
    """Build the canonical request from a repository root path."""
    return CanonicalRequest(
        image_path=root / "assets/samples/canonical-vlm-scene.svg",
        prompt=CANONICAL_PROMPT,
        seed=CANONICAL_SEED,
        max_new_tokens=CANONICAL_MAX_NEW_TOKENS,
    )
