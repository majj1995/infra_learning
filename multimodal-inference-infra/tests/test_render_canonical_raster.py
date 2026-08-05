import hashlib
from pathlib import Path
import subprocess
import sys

from tools import render_canonical_raster


EXPECTED_SHA256 = "3eef51223eac4baa61017ece05cb96ceae67c2d2d51493faa1a5de25c48b04e9"


def test_renderer_output_is_bound_to_the_fixed_digest():
    assert hashlib.sha256(render_canonical_raster.render_png_bytes()).hexdigest() == EXPECTED_SHA256


def test_renderer_check_rejects_matching_but_noncanonical_bytes(monkeypatch, tmp_path):
    replacement = b"replacement-render"
    output = tmp_path / "canonical-vlm-scene.png"
    output.write_bytes(replacement)
    monkeypatch.setattr(render_canonical_raster, "render_png_bytes", lambda: replacement)

    assert render_canonical_raster.main(["--output", str(output), "--check"]) == 1


def test_renderer_check_works_when_invoked_as_a_script():
    repository_root = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [
            sys.executable,
            "tools/render_canonical_raster.py",
            "--output",
            "assets/samples/canonical-vlm-scene.png",
            "--check",
        ],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
