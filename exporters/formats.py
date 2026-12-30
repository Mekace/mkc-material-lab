"""Multi-format image writers: PNG (8/16-bit), TGA (8-bit), TIFF (8/16-bit).

Supports true 16-bit per channel output for Grayscale, RGB (48-bit), and
RGBA (64-bit) in both PNG and TIFF without external dependencies beyond NumPy
and Pillow.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
import struct
import zlib

import numpy as np
from PIL import Image


class ExportFormat(str, Enum):
    PNG_8 = "png_8"
    PNG_16 = "png_16"
    TGA = "tga"
    TIFF_8 = "tiff_8"
    TIFF_16 = "tiff_16"

    @property
    def extension(self) -> str:
        if self in (ExportFormat.PNG_8, ExportFormat.PNG_16):
            return ".png"
        if self == ExportFormat.TGA:
            return ".tga"
        return ".tif"

    @property
    def display_name(self) -> str:
        return _FORMAT_LABELS[self]

    @property
    def is_16bit(self) -> bool:
        return self in (ExportFormat.PNG_16, ExportFormat.TIFF_16)


_FORMAT_LABELS: dict[ExportFormat, str] = {
    ExportFormat.PNG_8: "PNG (8-bit)",
    ExportFormat.PNG_16: "PNG (16-bit)",
    ExportFormat.TGA: "TGA (8-bit)",
    ExportFormat.TIFF_8: "TIFF (8-bit)",
    ExportFormat.TIFF_16: "TIFF (16-bit)",
}


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _write_png16(arr_u16: np.ndarray, path: Path) -> None:
    """Write a true 16-bit/channel Grayscale (L), RGB (48-bit), or RGBA (64-bit) PNG."""
    if arr_u16.ndim == 2:
        h, w = arr_u16.shape
        color_type = 0  # Grayscale 16-bit
        row_bytes = w * 2
    elif arr_u16.ndim == 3 and arr_u16.shape[2] in (3, 4):
        h, w, ch = arr_u16.shape
        color_type = 2 if ch == 3 else 6  # Truecolor RGB or RGBA 16-bit
        row_bytes = w * ch * 2
    else:
        raise ValueError(f"Unsupported array shape for 16-bit PNG: {arr_u16.shape}")

    big_endian = np.ascontiguousarray(arr_u16, dtype=">u2").reshape((h, row_bytes // 2))
    raw_rows = bytearray()
    raw_view = big_endian.view(np.uint8).reshape((h, row_bytes))
    for y in range(h):
        raw_rows.append(0)  # PNG filter type 0 (None)
        raw_rows.extend(raw_view[y].tobytes())

    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)

    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(payload)


def _write_tiff16(arr_u16: np.ndarray, path: Path) -> None:
    """Write a baseline little-endian 16-bit/channel Grayscale, RGB, or RGBA TIFF."""
    if arr_u16.ndim == 2:
        h, w = arr_u16.shape
        im = Image.frombuffer("I;16", (w, h), np.ascontiguousarray(arr_u16, dtype="<u2").tobytes(), "raw", "I;16", 0, 1)
        im.save(path, format="TIFF")
        return

    if arr_u16.ndim != 3 or arr_u16.shape[2] not in (3, 4):
        raise ValueError(f"Unsupported array shape for 16-bit TIFF: {arr_u16.shape}")

    h, w, ch = arr_u16.shape
    pixel_bytes = np.ascontiguousarray(arr_u16, dtype="<u2").tobytes()

    # Build standard baseline TIFF 6.0 IFD (tags sorted strictly ascending)
    # Header: 8 bytes -> IFD starts at offset 8
    entries: list[tuple[int, int, int, int]] = []
    num_entries = 11 if ch == 4 else 10
    ifd_size = 2 + num_entries * 12 + 4
    bps_offset = 8 + ifd_size
    bps_bytes = struct.pack(f"<{ch}H", *([16] * ch))
    data_offset = bps_offset + len(bps_bytes)

    # TIFF field types: SHORT=3, LONG=4
    entries.append((256, 4, 1, w))                    # ImageWidth
    entries.append((257, 4, 1, h))                    # ImageLength
    entries.append((258, 3, ch, bps_offset))          # BitsPerSample -> offset
    entries.append((259, 3, 1, 1))                    # Compression: 1 (None)
    entries.append((262, 3, 1, 2))                    # PhotometricInterpretation: 2 (RGB)
    entries.append((273, 4, 1, data_offset))          # StripOffsets
    entries.append((277, 3, 1, ch))                   # SamplesPerPixel
    entries.append((278, 4, 1, h))                    # RowsPerStrip
    entries.append((279, 4, 1, len(pixel_bytes)))     # StripByteCounts
    entries.append((284, 3, 1, 1))                    # PlanarConfiguration: 1 (Chunky)
    if ch == 4:
        entries.append((338, 3, 1, 2))                # ExtraSamples: 2 (Unassociated Alpha)

    out = bytearray()
    out.extend(b"II")
    out.extend(struct.pack("<HI", 42, 8))
    out.extend(struct.pack("<H", len(entries)))
    for tag, ftype, count, val in entries:
        out.extend(struct.pack("<HHII", tag, ftype, count, val))
    out.extend(struct.pack("<I", 0))  # Next IFD offset = 0
    out.extend(bps_bytes)
    out.extend(pixel_bytes)
    path.write_bytes(bytes(out))


def write_image(arr_float: np.ndarray, path: str | Path, fmt: ExportFormat) -> Path:
    """Write a float32 [0, 1] array ((H, W), (H, W, 3), or (H, W, 4)) to disk."""
    target = Path(path)
    if target.suffix.lower() != fmt.extension:
        target = target.with_suffix(fmt.extension)
    target.parent.mkdir(parents=True, exist_ok=True)

    clamped = np.clip(np.asarray(arr_float, dtype=np.float32), 0.0, 1.0)

    if fmt == ExportFormat.PNG_16:
        u16 = np.rint(clamped * 65535.0).astype(np.uint16)
        _write_png16(u16, target)
        return target

    if fmt == ExportFormat.TIFF_16:
        u16 = np.rint(clamped * 65535.0).astype(np.uint16)
        _write_tiff16(u16, target)
        return target

    # 8-bit formats: PNG_8, TGA, TIFF_8
    u8 = np.rint(clamped * 255.0).astype(np.uint8)
    if u8.ndim == 2:
        pil_img = Image.fromarray(u8, mode="L")
    elif u8.ndim == 3 and u8.shape[2] == 3:
        pil_img = Image.fromarray(u8, mode="RGB")
    elif u8.ndim == 3 and u8.shape[2] == 4:
        pil_img = Image.fromarray(u8, mode="RGBA")
    else:
        raise ValueError(f"Unsupported array shape for export: {u8.shape}")

    if fmt == ExportFormat.PNG_8:
        pil_img.save(target, format="PNG")
    elif fmt == ExportFormat.TGA:
        # TGA supports L, RGB, RGBA cleanly in Pillow
        pil_img.save(target, format="TGA")
    elif fmt == ExportFormat.TIFF_8:
        pil_img.save(target, format="TIFF")
    else:
        raise ValueError(f"Unsupported ExportFormat: {fmt}")

    return target
