"""The single deterministic image-and-text request reused throughout the guide."""

from dataclasses import dataclass
import hashlib
from pathlib import Path


CANONICAL_PROMPT = (
    "Describe the scene deterministically: list the count, color, and shape of "
    "each geometric object, then read the printed label exactly."
)
CANONICAL_SEED = 7
CANONICAL_MAX_NEW_TOKENS = 32
DECODING_STRATEGY = "greedy"
CANONICAL_IMAGE_IDENTITY = "assets/samples/canonical-vlm-scene.png"
CANONICAL_IMAGE_MEDIA_TYPE = "image/png"
CANONICAL_IMAGE_SHA256 = "3eef51223eac4baa61017ece05cb96ceae67c2d2d51493faa1a5de25c48b04e9"


@dataclass(frozen=True)
class CanonicalRequest:
    """Inputs and fixed decoding controls for the guide's shared VLM scene.

    Decoding is greedy (``do_sample=False`` in compatible runtimes), so the
    seed is recorded for reproducible surrounding execution rather than used
    as a sampling parameter.
    """

    image_path: Path
    image_identity: str
    image_media_type: str
    image_sha256: str
    prompt: str
    seed: int
    max_new_tokens: int


def load_canonical_request(root: Path) -> CanonicalRequest:
    """Build the canonical request from a repository root path."""
    image_path = root / CANONICAL_IMAGE_IDENTITY
    image_sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if image_sha256 != CANONICAL_IMAGE_SHA256:
        raise ValueError(
            "canonical raster SHA-256 mismatch: rebuild the pinned asset before use"
        )
    return CanonicalRequest(
        image_path=image_path,
        image_identity=CANONICAL_IMAGE_IDENTITY,
        image_media_type=CANONICAL_IMAGE_MEDIA_TYPE,
        image_sha256=image_sha256,
        prompt=CANONICAL_PROMPT,
        seed=CANONICAL_SEED,
        max_new_tokens=CANONICAL_MAX_NEW_TOKENS,
    )
