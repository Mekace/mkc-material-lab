"""Lospec palette parser (.hex, .gpl, .pal) and built-in procedural color palettes.

Strictly local file parsing — zero network calls or external APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct

import numpy as np


class PaletteFileError(ValueError):
    """Raised when a .hex, .gpl, or .pal palette file cannot be parsed."""


@dataclass(frozen=True)
class ColorPalette:
    """Ordered list of RGB colors in normalized [0.0, 1.0] float32 space."""

    name: str
    colors: tuple[tuple[float, float, float], ...]
    source_path: Path | None = None

    def to_rgba32f_row(self) -> np.ndarray:
        """Convert palette colors into a contiguous (1, N, 4) float32 RGBA 1D LUT."""
        n = max(1, len(self.colors))
        arr = np.ones((1, n, 4), dtype=np.float32)
        for idx, (r, g, b) in enumerate(self.colors):
            arr[0, idx, 0] = max(0.0, min(1.0, float(r)))
            arr[0, idx, 1] = max(0.0, min(1.0, float(g)))
            arr[0, idx, 2] = max(0.0, min(1.0, float(b)))
        return arr


def _hex_to_rgb(hex_str: str) -> tuple[float, float, float]:
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        raise PaletteFileError(f"Invalid hex color token: '{hex_str}'")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return (r, g, b)


# Curated built-in Color Ramp palettes (index matches color_ramp.frag preset enum)
BUILTIN_RAMPS: tuple[ColorPalette, ...] = (
    ColorPalette(
        name="MKC Ember",
        colors=(
            _hex_to_rgb("#08090D"),
            _hex_to_rgb("#1B1F2C"),
            _hex_to_rgb("#6E2A0E"),
            _hex_to_rgb("#EA580C"),
            _hex_to_rgb("#FB923C"),
            _hex_to_rgb("#F1EDE6"),
        ),
    ),
    ColorPalette(
        name="Rusted Metal",
        colors=(
            _hex_to_rgb("#1C1917"),
            _hex_to_rgb("#44271A"),
            _hex_to_rgb("#7C3418"),
            _hex_to_rgb("#B45309"),
            _hex_to_rgb("#78716C"),
            _hex_to_rgb("#A8A29E"),
        ),
    ),
    ColorPalette(
        name="Mossy Pixel Grass",
        colors=(
            _hex_to_rgb("#14281D"),
            _hex_to_rgb("#1F472A"),
            _hex_to_rgb("#356F33"),
            _hex_to_rgb("#5EA138"),
            _hex_to_rgb("#96C948"),
            _hex_to_rgb("#D4E77A"),
        ),
    ),
    ColorPalette(
        name="Worn Poster Paper",
        colors=(
            _hex_to_rgb("#7A6E5D"),
            _hex_to_rgb("#A99B84"),
            _hex_to_rgb("#CEC2AB"),
            _hex_to_rgb("#E5DAC7"),
            _hex_to_rgb("#F1EDE6"),
        ),
    ),
    ColorPalette(
        name="Cold Basalt",
        colors=(
            _hex_to_rgb("#0F1218"),
            _hex_to_rgb("#222834"),
            _hex_to_rgb("#3D4656"),
            _hex_to_rgb("#677285"),
            _hex_to_rgb("#9FA8B8"),
        ),
    ),
    ColorPalette(
        name="Desert Sandstone",
        colors=(
            _hex_to_rgb("#3B2416"),
            _hex_to_rgb("#754829"),
            _hex_to_rgb("#B37644"),
            _hex_to_rgb("#D9A875"),
            _hex_to_rgb("#F0D7B4"),
        ),
    ),
)


def parse_hex_palette(text: str, name: str = "HEX Palette", source_path: Path | None = None) -> ColorPalette:
    """Parse Lospec .hex palette text (one 6-digit hex color per line)."""
    colors: list[tuple[float, float, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith(";"):
            continue
        # Strip optional inline comment after whitespace
        token = line.split()[0]
        if token.startswith("#") and len(token) not in (4, 7):
            # Treat non-color # lines as comments
            continue
        if re.fullmatch(r"#?(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})", token):
            colors.append(_hex_to_rgb(token))
        else:
            raise PaletteFileError(f"Unrecognized line in .hex palette: '{raw_line}'")

    if not colors:
        raise PaletteFileError("No valid colors found in .hex palette file.")
    return ColorPalette(name=name, colors=tuple(colors[:256]), source_path=source_path)


def parse_gpl_palette(text: str, name: str = "GPL Palette", source_path: Path | None = None) -> ColorPalette:
    """Parse GIMP / Lospec .gpl palette format."""
    lines = text.splitlines()
    if not lines or not lines[0].strip().startswith("GIMP Palette"):
        raise PaletteFileError("Missing 'GIMP Palette' header in .gpl file.")

    parsed_name = name
    colors: list[tuple[float, float, float]] = []
    rgb_re = re.compile(r"^\s*(\d{1,3})\s+(\d{1,3})\s+(\d{1,3})(?:\s+.*)?$")

    for raw_line in lines[1:]:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("Name:"):
            parsed_name = line.split(":", 1)[1].strip() or parsed_name
            continue
        if line.startswith("Columns:"):
            continue
        match = rgb_re.match(raw_line)
        if not match:
            raise PaletteFileError(f"Malformed color entry in .gpl file: '{raw_line}'")
        r, g, b = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise PaletteFileError(f"RGB value out of 0..255 range in .gpl file: {(r, g, b)}")
        colors.append((r / 255.0, g / 255.0, b / 255.0))

    if not colors:
        raise PaletteFileError("No valid colors found in .gpl palette file.")
    return ColorPalette(name=parsed_name, colors=tuple(colors[:256]), source_path=source_path)


def parse_pal_palette(raw_bytes: bytes, name: str = "PAL Palette", source_path: Path | None = None) -> ColorPalette:
    """Parse JASC-PAL text format or Microsoft RIFF PAL binary format (.pal)."""
    # 1. Binary Microsoft RIFF PAL
    if len(raw_bytes) >= 24 and raw_bytes[0:4] == b"RIFF" and raw_bytes[8:12] == b"PAL ":
        idx = raw_bytes.find(b"data", 12)
        if idx < 0 or idx + 12 > len(raw_bytes):
            raise PaletteFileError("Malformed RIFF PAL file: missing 'data' chunk.")
        _chunk_size, _version, num_entries = struct.unpack_from("<IHH", raw_bytes, idx + 4)
        offset = idx + 12
        colors: list[tuple[float, float, float]] = []
        for i in range(min(num_entries, 256)):
            pos = offset + i * 4
            if pos + 3 > len(raw_bytes):
                break
            r, g, b = raw_bytes[pos], raw_bytes[pos + 1], raw_bytes[pos + 2]
            colors.append((r / 255.0, g / 255.0, b / 255.0))
        if not colors:
            raise PaletteFileError("No colors found in RIFF .pal file.")
        return ColorPalette(name=name, colors=tuple(colors), source_path=source_path)

    # 2. JASC-PAL text format
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise PaletteFileError(f"Unrecognized binary .pal file: {exc}") from exc

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4 or lines[0] != "JASC-PAL":
        raise PaletteFileError("Missing 'JASC-PAL' header in .pal file.")

    try:
        expected_count = int(lines[2])
    except ValueError as exc:
        raise PaletteFileError(f"Invalid color count in JASC-PAL: '{lines[2]}'") from exc

    colors_text: list[tuple[float, float, float]] = []
    for raw_line in lines[3 : 3 + max(expected_count, 1)]:
        parts = raw_line.split()
        if len(parts) < 3:
            raise PaletteFileError(f"Malformed RGB triplet in JASC-PAL: '{raw_line}'")
        r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise PaletteFileError(f"RGB value out of 0..255 range in JASC-PAL: {(r, g, b)}")
        colors_text.append((r / 255.0, g / 255.0, b / 255.0))

    if not colors_text:
        raise PaletteFileError("No valid colors found in JASC-PAL file.")
    return ColorPalette(name=name, colors=tuple(colors_text[:256]), source_path=source_path)


def load_palette_file(path: str | Path) -> ColorPalette:
    """Load a Lospec / GIMP / JASC / RIFF palette from .hex, .gpl, or .pal file."""
    src = Path(path)
    if not src.is_file():
        raise PaletteFileError(f"Palette file not found: {src}")

    ext = src.suffix.lower()
    if ext == ".hex":
        return parse_hex_palette(src.read_text(encoding="utf-8"), name=src.stem, source_path=src)
    if ext == ".gpl":
        return parse_gpl_palette(src.read_text(encoding="utf-8"), name=src.stem, source_path=src)
    if ext == ".pal":
        return parse_pal_palette(src.read_bytes(), name=src.stem, source_path=src)

    raise PaletteFileError(
        f"Unsupported palette extension '{ext}'. Supported formats: .hex, .gpl, .pal"
    )
