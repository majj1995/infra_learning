import hashlib
import struct

import pytest

from labs.common.canonical_request import load_canonical_request


def test_canonical_request_exposes_a_real_raster_identity_and_digest():
    """Pointing back to SVG or omitting the content digest must fail."""
    repository_root = __import__("pathlib").Path(__file__).resolve().parents[1]

    request = load_canonical_request(repository_root)

    image_bytes = request.image_path.read_bytes()
    assert request.image_identity == "assets/samples/canonical-vlm-scene.png"
    assert request.image_path.name == "canonical-vlm-scene.png"
    assert request.image_media_type == "image/png"
    assert request.image_sha256 == "3eef51223eac4baa61017ece05cb96ceae67c2d2d51493faa1a5de25c48b04e9"
    assert request.image_sha256 == hashlib.sha256(image_bytes).hexdigest()
    assert len(request.image_sha256) == 64
    assert image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", image_bytes[16:24]) == (480, 288)


def test_canonical_request_rejects_replaced_raster_instead_of_accepting_a_new_digest(
    tmp_path,
):
    """Recomputing identity from whatever bytes are present defeats the pin."""
    image_path = tmp_path / "assets" / "samples" / "canonical-vlm-scene.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"replacement")

    with pytest.raises(ValueError, match="canonical raster SHA-256"):
        load_canonical_request(tmp_path)
