"""Deterministically rebuild the canonical 480x288 RGB PNG with stdlib only."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
import sys
import zlib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.common.canonical_request import CANONICAL_IMAGE_SHA256


WIDTH = 480
HEIGHT = 288
BACKGROUND = (248, 250, 252)
RED = (229, 57, 53)
BLUE = (30, 136, 229)
GREEN = (67, 160, 71)
INK = (31, 41, 55)
_FONT = {
    "V": ("10001", "10001", "10001", "10001", "01010", "01010", "00100"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
}


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))


def render_png_bytes() -> bytes:
    """Return the byte-identical canonical scene as a minimal RGB PNG."""
    pixels = bytearray(BACKGROUND * (WIDTH * HEIGHT))

    def set_pixel(x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            offset = (y * WIDTH + x) * 3
            pixels[offset : offset + 3] = bytes(color)

    for y in range(80, 184):
        for x in range(214, 326):
            set_pixel(x, y, BLUE)

    radius_squared = 52 * 52
    for y in range(80, 185):
        for x in range(58, 163):
            if (x - 110) ** 2 + (y - 132) ** 2 <= radius_squared:
                set_pixel(x, y, RED)

    for y in range(78, 185):
        half_width = (y - 78) * 50 // 106
        for x in range(400 - half_width, 401 + half_width):
            set_pixel(x, y, GREEN)

    label = "VLM-7"
    scale = 4
    glyph_width = 5 * scale
    spacing = scale
    text_width = len(label) * glyph_width + (len(label) - 1) * spacing
    origin_x = (WIDTH - text_width) // 2
    origin_y = 218
    for index, character in enumerate(label):
        glyph = _FONT[character]
        glyph_x = origin_x + index * (glyph_width + spacing)
        for row, bits in enumerate(glyph):
            for column, bit in enumerate(bits):
                if bit == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            set_pixel(glyph_x + column * scale + dx, origin_y + row * scale + dy, INK)

    scanlines = b"".join(
        b"\x00" + pixels[y * WIDTH * 3 : (y + 1) * WIDTH * 3]
        for y in range(HEIGHT)
    )
    signature = b"\x89PNG\r\n\x1a\n"
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    return (
        signature
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines, level=9))
        + _png_chunk(b"IEND", b"")
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Fail if output differs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rendered = render_png_bytes()
    if hashlib.sha256(rendered).hexdigest() != CANONICAL_IMAGE_SHA256:
        return 1
    if args.check:
        return 0 if args.output.is_file() and args.output.read_bytes() == rendered else 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
