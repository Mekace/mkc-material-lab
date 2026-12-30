"""Flipbook / Sprite Sheet & Image Sequence Exporter for seamless u_time loops."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import time
from typing import Callable

import numpy as np

from core.engine import ComputeEngine
from core.layer import LayerStack
from core.pbr import PBRChannel, PBRSettings
from exporters.formats import ExportFormat, write_image
from exporters.pipeline import (
    CancelCheck,
    ExportCancelledError,
    ExportedFileInfo,
    _sanitize_base_name,
)


FlipbookProgressCallback = Callable[[int, int, float], None]  # (frame_idx_1based, total, t)


class FlipbookMode(str, Enum):
    SPRITE_SHEET = "sprite_sheet"
    IMAGE_SEQUENCE = "image_sequence"

    @property
    def label(self) -> str:
        return (
            "Sprite Sheet Atlası (Izgara)"
            if self == FlipbookMode.SPRITE_SHEET
            else "Sıralı Kareler (Image Sequence)"
        )


@dataclass
class FlipbookConfig:
    """Configuration for exporting a looping u_time Sprite Sheet or numbered frame sequence."""

    output_dir: Path
    base_name: str = "flipbook"
    mode: FlipbookMode = FlipbookMode.SPRITE_SHEET
    cols: int = 4
    rows: int = 4
    frame_count: int | None = None
    frame_resolution: tuple[int, int] = (256, 256)
    export_format: ExportFormat = ExportFormat.PNG_8
    channel: PBRChannel = PBRChannel.COMPOSITE


@dataclass(frozen=True)
class FlipbookExportResult:
    files: tuple[ExportedFileInfo, ...]
    frame_count: int
    grid: tuple[int, int]
    sheet_resolution: tuple[int, int]
    elapsed_ms: float


def export_flipbook(
    engine: ComputeEngine | None,
    stack: LayerStack,
    pbr_settings: PBRSettings,
    config: FlipbookConfig,
    *,
    progress_cb: FlipbookProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> FlipbookExportResult:
    """Render seamless looping frames across u_time in [0, 1) to a Sprite Sheet or sequence.

    Pass `engine=None` from a background QThread so the temporary EGL context lives
    exclusively on the worker thread without touching the main thread's context.
    """
    if cancel_check is not None and cancel_check():
        raise ExportCancelledError("Flipbook dışa aktarımı iptal edildi.")

    t0 = time.perf_counter()
    cols = max(1, min(16, int(config.cols)))
    rows = max(1, min(16, int(config.rows)))
    if config.mode == FlipbookMode.SPRITE_SHEET:
        total_frames = (
            cols * rows
            if config.frame_count is None
            else max(1, min(cols * rows, int(config.frame_count)))
        )
    else:
        total_frames = max(1, min(256, int(config.frame_count or (cols * rows))))

    fw, fh = max(16, int(config.frame_resolution[0])), max(16, int(config.frame_resolution[1]))
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_base = _sanitize_base_name(config.base_name)
    bit_depth = 16 if config.export_format.is_16bit else 8

    work_stack = LayerStack.from_dict(stack.to_dict())
    work_stack.set_resolution(fw, fh)

    written: list[ExportedFileInfo] = []

    try:
        with ComputeEngine(resolution=(fw, fh), enable_checkpoints=False) as fb_eng:
            if config.mode == FlipbookMode.SPRITE_SHEET:
                sheet_w = cols * fw
                sheet_h = rows * fh
                atlas = np.zeros((sheet_h, sheet_w, 4), dtype=np.float32)

                for idx in range(total_frames):
                    if cancel_check is not None and cancel_check():
                        raise ExportCancelledError(
                            f"Flipbook {idx}/{total_frames} karesinde iptal edildi."
                        )
                    u_time = idx / float(total_frames)
                    frame = fb_eng.render_pbr_channel_to_numpy(
                        work_stack,
                        pbr_settings,
                        config.channel,
                        flip_y=True,
                        time=u_time,
                    )
                    r = idx // cols
                    c = idx % cols
                    atlas[r * fh : (r + 1) * fh, c * fw : (c + 1) * fw, :] = frame
                    if progress_cb is not None:
                        progress_cb(idx + 1, total_frames, u_time)

                if cancel_check is not None and cancel_check():
                    raise ExportCancelledError("Flipbook atlası yazılmadan önce iptal edildi.")

                ch_suffix = "" if config.channel == PBRChannel.COMPOSITE else f"_{config.channel.value}"
                filename = f"{safe_base}{ch_suffix}_{cols}x{rows}{config.export_format.extension}"
                path = write_image(atlas, out_dir / filename, config.export_format)
                written.append(
                    ExportedFileInfo(
                        path=path,
                        display_name=f"Sprite Sheet {cols}×{rows}",
                        channels=4,
                        bit_depth=bit_depth,
                        size_bytes=path.stat().st_size,
                    )
                )
                final_res = (sheet_w, sheet_h)
            else:
                digits = max(3, len(str(total_frames)))
                ch_suffix = "" if config.channel == PBRChannel.COMPOSITE else f"_{config.channel.value}"
                for idx in range(total_frames):
                    if cancel_check is not None and cancel_check():
                        raise ExportCancelledError(
                            f"Flipbook sekansı {idx}/{total_frames} karesinde iptal edildi."
                        )
                    u_time = idx / float(total_frames)
                    frame = fb_eng.render_pbr_channel_to_numpy(
                        work_stack,
                        pbr_settings,
                        config.channel,
                        flip_y=True,
                        time=u_time,
                    )
                    filename = f"{safe_base}{ch_suffix}_{idx:0{digits}d}{config.export_format.extension}"
                    path = write_image(frame, out_dir / filename, config.export_format)
                    written.append(
                        ExportedFileInfo(
                            path=path,
                            display_name=f"Frame {idx + 1}/{total_frames}",
                            channels=4,
                            bit_depth=bit_depth,
                            size_bytes=path.stat().st_size,
                        )
                    )
                    if progress_cb is not None:
                        progress_cb(idx + 1, total_frames, u_time)
                final_res = (fw, fh)
    finally:
        if engine is not None:
            engine.gl_context.make_current()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return FlipbookExportResult(
        files=tuple(written),
        frame_count=total_frames,
        grid=(cols, rows),
        sheet_resolution=final_res,
        elapsed_ms=elapsed_ms,
    )
