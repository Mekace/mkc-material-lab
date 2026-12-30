"""High-level Material Export Pipeline combining GPU evaluation, Channel Packing & Format I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Callable

import numpy as np

from core.engine import ComputeEngine
from core.layer import LayerStack
from core.pbr import PBRChannel, PBRSettings
from exporters.formats import ExportFormat, write_image
from exporters.packer import PACKER_PRESETS, PackedMapSpec, pack_map


class ExportCancelledError(RuntimeError):
    """Raised cooperatively when an in-flight export job is cancelled."""


CancelCheck = Callable[[], bool]
ExportProgressCallback = Callable[[int, int, str], None]  # (current, total, step_text)


@dataclass
class ExportConfig:
    """Complete export job specification (non-destructive; never mutates interactive stack)."""

    output_dir: Path
    base_name: str = "material"
    resolution: tuple[int, int] = (1024, 1024)
    export_format: ExportFormat = ExportFormat.PNG_8
    preset_id: str = "unreal_orm"
    enabled_suffixes: set[str] | None = None  # None = export all maps in preset
    custom_spec: PackedMapSpec | None = None
    normal_flip_y_override: bool | None = None


@dataclass(frozen=True)
class ExportedFileInfo:
    path: Path
    display_name: str
    channels: int
    bit_depth: int
    size_bytes: int


@dataclass(frozen=True)
class ExportResult:
    files: tuple[ExportedFileInfo, ...]
    resolution: tuple[int, int]
    export_format: ExportFormat
    elapsed_ms: float


def _sanitize_base_name(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in name.strip())
    return cleaned.strip("._") or "material"


def resolve_export_specs(config: ExportConfig) -> list[PackedMapSpec]:
    """Return the ordered list of PackedMapSpecs active for an ExportConfig."""
    if config.preset_id == "custom_packed" and config.custom_spec is not None:
        return [config.custom_spec]

    if config.preset_id not in PACKER_PRESETS:
        raise KeyError(f"Unknown channel packer preset: '{config.preset_id}'")

    preset = PACKER_PRESETS[config.preset_id]
    if config.enabled_suffixes is None:
        return list(preset.maps)
    return [spec for spec in preset.maps if spec.suffix in config.enabled_suffixes]


def _check_cancel(cancel_check: CancelCheck | None) -> None:
    if cancel_check is not None and cancel_check():
        raise ExportCancelledError("Dışa aktarma kullanıcı tarafından iptal edildi.")


def export_material(
    engine: ComputeEngine | None,
    stack: LayerStack,
    pbr_settings: PBRSettings,
    config: ExportConfig,
    *,
    progress_cb: ExportProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> ExportResult:
    """Evaluate stack at target resolution, pack requested channels, and save files.

    When `engine is None` (e.g. inside a background QThread worker), this function
    creates and destroys its own thread-local ModernGL EGL context without touching
    any external context.
    """
    t0 = time.perf_counter()
    _check_cancel(cancel_check)
    specs = resolve_export_specs(config)
    if not specs:
        raise ValueError("Dışa aktarılacak en az bir harita seçilmelidir.")

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_base = _sanitize_base_name(config.base_name)
    width, height = int(config.resolution[0]), int(config.resolution[1])

    total_steps = len(specs) + 1
    if progress_cb is not None:
        progress_cb(0, total_steps, f"GPU değerlendirmesi ({width}×{height})...")

    # Apply preset or user normal Y-convention without mutating caller's PBRSettings
    eff_pbr = PBRSettings.from_dict(pbr_settings.to_dict())
    preset = PACKER_PRESETS.get(config.preset_id)
    if config.normal_flip_y_override is not None:
        eff_pbr.normal_flip_y = config.normal_flip_y_override
    elif preset is not None and preset.normal_flip_y is not None:
        eff_pbr.normal_flip_y = preset.normal_flip_y

    # Determine minimal set of PBR channels needed across all selected output maps
    needed_channels: set[PBRChannel] = set()
    for spec in specs:
        needed_channels.update(spec.required_pbr_channels())

    needs_pbr = any(ch != PBRChannel.COMPOSITE for ch in needed_channels)

    # Evaluate on a dedicated checkpoint-free engine when engine is None (worker thread)
    # or when exporting at a different resolution (preserves interactive viewport cache).
    use_temp_engine = engine is None or (width, height) != stack.resolution
    maps_np: dict[PBRChannel, np.ndarray] = {}

    if use_temp_engine:
        export_stack = LayerStack.from_dict(stack.to_dict())
        export_stack.set_resolution(width, height)
        with ComputeEngine(resolution=(width, height), enable_checkpoints=False) as exp_eng:
            _check_cancel(cancel_check)
            if needs_pbr:
                pbr_maps = exp_eng.derive_pbr(export_stack, eff_pbr)
                for ch in needed_channels:
                    _check_cancel(cancel_check)
                    maps_np[ch] = pbr_maps.get(ch).read_numpy(flip_y=True)
            else:
                maps_np[PBRChannel.COMPOSITE] = exp_eng.render_to_numpy(export_stack, flip_y=True)
        if engine is not None:
            engine.gl_context.make_current()
    else:
        assert engine is not None
        _check_cancel(cancel_check)
        if needs_pbr:
            pbr_maps = engine.derive_pbr(stack, eff_pbr)
            for ch in needed_channels:
                _check_cancel(cancel_check)
                maps_np[ch] = pbr_maps.get(ch).read_numpy(flip_y=True)
        else:
            maps_np[PBRChannel.COMPOSITE] = engine.render_to_numpy(stack, flip_y=True)

    if progress_cb is not None:
        progress_cb(1, total_steps, "Kanallar paketleniyor...")

    exported: list[ExportedFileInfo] = []
    bit_depth = 16 if config.export_format.is_16bit else 8

    for idx, spec in enumerate(specs, start=1):
        _check_cancel(cancel_check)
        filename = f"{safe_base}{spec.suffix}{config.export_format.extension}"
        if progress_cb is not None:
            progress_cb(idx, total_steps, f"Yazılıyor ({idx}/{len(specs)}): {filename}")
        packed = pack_map(maps_np, spec, (height, width))
        written = write_image(packed, out_dir / filename, config.export_format)
        exported.append(
            ExportedFileInfo(
                path=written,
                display_name=spec.display_name,
                channels=spec.num_channels,
                bit_depth=bit_depth,
                size_bytes=written.stat().st_size,
            )
        )
        if progress_cb is not None:
            progress_cb(idx + 1, total_steps, f"Kaydedildi: {filename}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ExportResult(
        files=tuple(exported),
        resolution=(width, height),
        export_format=config.export_format,
        elapsed_ms=elapsed_ms,
    )
