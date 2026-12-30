"""Batch Seed Variation Exporter — generate N procedural variations in one click."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

from core.engine import ComputeEngine
from core.layer import LayerStack
from core.pbr import PBRSettings
from exporters.formats import ExportFormat
from exporters.packer import PackedMapSpec
from exporters.pipeline import (
    CancelCheck,
    ExportCancelledError,
    ExportConfig,
    ExportedFileInfo,
    export_material,
)


ProgressCallback = Callable[[int, int, int], None]  # (current_index, total_count, seed_offset)


@dataclass
class BatchSeedConfig:
    """Configuration for exporting N seed-shifted variations of the same layer graph."""

    output_dir: Path
    base_name: str = "material"
    count: int = 10
    start_seed_offset: int = 0
    seed_step: int = 1
    resolution: tuple[int, int] = (512, 512)
    export_format: ExportFormat = ExportFormat.PNG_8
    preset_id: str = "graphic_overlay"
    enabled_suffixes: set[str] | None = None
    custom_spec: PackedMapSpec | None = None
    normal_flip_y_override: bool | None = None
    subfolder_per_variation: bool = False


@dataclass(frozen=True)
class BatchExportResult:
    variation_count: int
    files: tuple[ExportedFileInfo, ...]
    output_dir: Path
    elapsed_ms: float


def export_batch_seeds(
    engine: ComputeEngine | None,
    stack: LayerStack,
    pbr_settings: PBRSettings,
    config: BatchSeedConfig,
    *,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> BatchExportResult:
    """Generate N seed variations non-destructively without modifying the interactive LayerStack.

    Pass `engine=None` from a background QThread so the temporary EGL context lives
    exclusively on the worker thread without touching the main thread's context.
    """
    if cancel_check is not None and cancel_check():
        raise ExportCancelledError("Toplu varyasyon üretimi iptal edildi.")

    count = max(1, min(200, int(config.count)))
    step = max(1, int(config.seed_step))
    t0 = time.perf_counter()

    out_root = Path(config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Clone stack once and reuse a single checkpoint-free export engine across all N variations!
    base_dict = stack.to_dict()
    original_seeds = [int(item.get("seed", 42)) for item in base_dict["layers"]]
    work_stack = LayerStack.from_dict(base_dict)
    work_stack.set_resolution(int(config.resolution[0]), int(config.resolution[1]))

    all_files: list[ExportedFileInfo] = []
    width_digits = max(2, len(str(count)))

    try:
        with ComputeEngine(resolution=work_stack.resolution, enable_checkpoints=False) as batch_eng:
            for idx in range(count):
                if cancel_check is not None and cancel_check():
                    raise ExportCancelledError(
                        f"Toplu varyasyon {idx}/{count} adımında iptal edildi."
                    )
                seed_offset = int(config.start_seed_offset) + idx * step
                for layer, orig_seed in zip(work_stack.layers, original_seeds):
                    layer.set_seed(orig_seed + seed_offset)

                var_tag = f"v{idx + 1:0{width_digits}d}_s{seed_offset}"
                var_dir = (out_root / var_tag) if config.subfolder_per_variation else out_root
                var_base = (
                    config.base_name
                    if config.subfolder_per_variation
                    else f"{config.base_name}_{var_tag}"
                )

                res = export_material(
                    batch_eng,
                    work_stack,
                    pbr_settings,
                    ExportConfig(
                        output_dir=var_dir,
                        base_name=var_base,
                        resolution=work_stack.resolution,
                        export_format=config.export_format,
                        preset_id=config.preset_id,
                        enabled_suffixes=config.enabled_suffixes,
                        custom_spec=config.custom_spec,
                        normal_flip_y_override=config.normal_flip_y_override,
                    ),
                    cancel_check=cancel_check,
                )
                all_files.extend(res.files)
                if progress_cb is not None:
                    progress_cb(idx + 1, count, seed_offset)
    finally:
        # Re-bind caller's interactive engine EGL context ONLY when running on caller's thread
        if engine is not None:
            engine.gl_context.make_current()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BatchExportResult(
        variation_count=count,
        files=tuple(all_files),
        output_dir=out_root,
        elapsed_ms=elapsed_ms,
    )
