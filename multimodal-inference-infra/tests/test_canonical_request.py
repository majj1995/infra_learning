import hashlib
import struct

from labs.common.canonical_request import load_canonical_request


def test_canonical_request_exposes_a_real_raster_identity_and_digest():
    """Pointing back to SVG or omitting the content digest must fail."""
    repository_root = __import__("pathlib").Path(__file__).resolve().parents[1]

    request = load_canonical_request(repository_root)

    image_bytes = request.image_path.read_bytes()
    assert request.image_identity == "assets/samples/canonical-vlm-scene.png"
    assert request.image_path.name == "canonical-vlm-scene.png"
    assert request.image_media_type == "image/png"
    assert request.image_sha256 == hashlib.sha256(image_bytes).hexdigest()
    assert len(request.image_sha256) == 64
    assert image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", image_bytes[16:24]) == (480, 288)
