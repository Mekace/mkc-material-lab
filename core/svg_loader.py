"""High-resolution local SVG rasterizer for SVG Mask / Badge / Decal layers.

Completely independent from PySide6 at import time. Supports:
1. Optional pluggable rasterizer callback (e.g. QtSvg.QSvgRenderer registered by UI)
2. Native `rsvg-convert` (`librsvg`) if available on PATH
3. Pure-Python XML + Pillow basic geometric SVG fallback
"""

from __future__ import annotations

import io
from pathlib import Path
import shutil
import subprocess
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw


SVGRasterizerFn = Callable[[Path, int, int], np.ndarray]

_CUSTOM_RASTERIZER: SVGRasterizerFn | None = None


class SVGLoadError(ValueError):
    """Raised when a local .svg file cannot be loaded or rasterized."""


def register_svg_rasterizer(fn: SVGRasterizerFn | None) -> None:
    """Register an in-process SVG rasterizer (e.g. QtSvg.QSvgRenderer from the GUI)."""
    global _CUSTOM_RASTERIZER  # noqa: PLW0603
    _CUSTOM_RASTERIZER = fn


def _rasterize_via_rsvg(path: Path, width: int, height: int) -> np.ndarray | None:
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        return None
    proc = subprocess.run(
        [
            rsvg,
            "--width",
            str(width),
            "--height",
            str(height),
            "--keep-aspect-ratio",
            "--format",
            "png",
            str(path),
        ],
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None

    with Image.open(io.BytesIO(proc.stdout)) as img:
        rgba = img.convert("RGBA")
        # Center inside exact (width, height) transparent canvas when aspect differs
        if rgba.size != (width, height):
            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            ox = (width - rgba.width) // 2
            oy = (height - rgba.height) // 2
            canvas.paste(rgba, (ox, oy))
            rgba = canvas
        return np.asarray(rgba, dtype=np.float32) / 255.0


def _parse_float(raw: str | None, default: float = 0.0) -> float:
    if not raw:
        return default
    cleaned = raw.strip().replace("px", "").replace("pt", "")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _rasterize_basic_xml_fallback(path: Path, width: int, height: int) -> np.ndarray:
    """Minimal pure-Python SVG geometric shape fallback when neither QtSvg nor rsvg exists."""
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError as exc:
        raise SVGLoadError(f"Malformed SVG XML '{path}': {exc}") from exc

    vb = root.attrib.get("viewBox")
    if vb:
        parts = [float(p) for p in vb.replace(",", " ").split()[:4]]
        vx, vy, vw, vh = parts
    else:
        vx, vy = 0.0, 0.0
        vw = max(1.0, _parse_float(root.attrib.get("width"), float(width)))
        vh = max(1.0, _parse_float(root.attrib.get("height"), float(height)))

    scale = min(width / max(vw, 1e-4), height / max(vh, 1e-4))
    ox = (width - vw * scale) * 0.5 - vx * scale
    oy = (height - vh * scale) * 0.5 - vy * scale

    def tx(x: float) -> float:
        return x * scale + ox

    def ty(y: float) -> float:
        return y * scale + oy

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        fill = (255, 255, 255, 255)
        if tag == "rect":
            x = _parse_float(elem.attrib.get("x"))
            y = _parse_float(elem.attrib.get("y"))
            rw = _parse_float(elem.attrib.get("width"))
            rh = _parse_float(elem.attrib.get("height"))
            draw.rectangle([tx(x), ty(y), tx(x + rw), ty(y + rh)], fill=fill)
        elif tag == "circle":
            cx = _parse_float(elem.attrib.get("cx"))
            cy = _parse_float(elem.attrib.get("cy"))
            r = _parse_float(elem.attrib.get("r"))
            draw.ellipse([tx(cx - r), ty(cy - r), tx(cx + r), ty(cy + r)], fill=fill)
        elif tag == "ellipse":
            cx = _parse_float(elem.attrib.get("cx"))
            cy = _parse_float(elem.attrib.get("cy"))
            rx = _parse_float(elem.attrib.get("rx"))
            ry = _parse_float(elem.attrib.get("ry"))
            draw.ellipse([tx(cx - rx), ty(cy - ry), tx(cx + rx), ty(cy + ry)], fill=fill)
        elif tag == "polygon":
            pts_raw = elem.attrib.get("points", "").replace(",", " ").split()
            coords = [
                (tx(float(pts_raw[i])), ty(float(pts_raw[i + 1])))
                for i in range(0, len(pts_raw) - 1, 2)
            ]
            if len(coords) >= 3:
                draw.polygon(coords, fill=fill)

    return np.asarray(canvas, dtype=np.float32) / 255.0


def rasterize_svg(path: str | Path, width: int, height: int) -> np.ndarray:
    """Rasterize a local .svg file to a top-down (H, W, 4) float32 RGBA array in [0, 1]."""
    src = Path(path)
    if not src.is_file():
        raise SVGLoadError(f"SVG file not found: {src}")

    w = max(16, int(width))
    h = max(16, int(height))

    if _CUSTOM_RASTERIZER is not None:
        arr = _CUSTOM_RASTERIZER(src, w, h)
        if arr is not None and arr.shape == (h, w, 4):
            return np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)

    rsvg_arr = _rasterize_via_rsvg(src, w, h)
    if rsvg_arr is not None:
        return np.clip(rsvg_arr, 0.0, 1.0)

    return _rasterize_basic_xml_fallback(src, w, h)
