"""Phase 5 tests: Presets Library, Batch Seed, Lospec Palettes (.hex/.gpl/.pal), and SVG Mask/Badge/Decal."""

from __future__ import annotations

import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest

from core import (
    BUILTIN_PRESETS,
    BUILTIN_RAMPS,
    BlendMode,
    ComputeEngine,
    Layer,
    LayerStack,
    PBRPreviewRenderer,
    PBRSettings,
    PaletteFileError,
    Preview3DState,
    PreviewMesh,
    delete_user_preset,
    load_palette_file,
    load_user_presets,
    render_preset_thumbnail,
    save_user_preset,
)
from core.project import APP_ID, create_default_project
from exporters import BatchSeedConfig, ExportFormat, export_batch_seeds


OUTPUT_DIR = Path(__file__).resolve().parent / "output"


SAMPLE_BADGE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">
  <polygon points="128,18 224,72 224,184 128,238 32,184 32,72" fill="none" stroke="#FFFFFF" stroke-width="14"/>
  <path d="M58 164 L108 92 L130 92 L140 112 L108 164 Z" fill="#EA580C"/>
  <path d="M118 164 L168 92 L192 92 L142 164 Z" fill="#EA580C"/>
  <polygon points="172,158 202,116 202,190" fill="#EA580C"/>
</svg>
"""


def _write_sample_palettes(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    hex_path = tmp_path / "sunset4.hex"
    hex_path.write_text("#08090D\n7c2d12\nEA580C\n#F1EDE6\n", encoding="utf-8")

    gpl_path = tmp_path / "cyber4.gpl"
    gpl_path.write_text(
        "GIMP Palette\nName: Cyber 4\nColumns: 4\n# Lospec comment\n"
        " 10  12  24  Deep\n 40  90 140  Mid\n234  88  12  Orange\n241 237 230  Cream\n",
        encoding="utf-8",
    )

    jasc_path = tmp_path / "retro3.pal"
    jasc_path.write_text(
        "JASC-PAL\n0100\n3\n12 14 20\n234 88 12\n241 237 230\n",
        encoding="utf-8",
    )

    # Binary Microsoft RIFF PAL
    riff_path = tmp_path / "riff3.pal"
    entries = bytes([10, 20, 30, 0, 200, 80, 20, 0, 240, 235, 225, 0])
    data_chunk = b"data" + struct.pack("<IHH", len(entries) + 4, 0x0300, 3) + entries
    riff = b"RIFF" + struct.pack("<I", 4 + len(data_chunk)) + b"PAL " + data_chunk
    riff_path.write_bytes(riff)

    return hex_path, gpl_path, jasc_path, riff_path


def test_lospec_palette_parsers_and_gpu_color_ramp_and_pixel_art(tmp_path: Path) -> None:
    """Parse .hex, .gpl, JASC .pal, and RIFF .pal and apply them to Color Ramp and Pixel Art."""
    hex_path, gpl_path, jasc_path, riff_path = _write_sample_palettes(tmp_path)

    p_hex = load_palette_file(hex_path)
    assert len(p_hex.colors) == 4
    assert p_hex.colors[2] == pytest.approx((0xEA / 255.0, 0x58 / 255.0, 0x0C / 255.0), abs=1e-4)

    p_gpl = load_palette_file(gpl_path)
    assert p_gpl.name == "Cyber 4"
    assert len(p_gpl.colors) == 4

    p_jasc = load_palette_file(jasc_path)
    assert len(p_jasc.colors) == 3

    p_riff = load_palette_file(riff_path)
    assert len(p_riff.colors) == 3

    bad_file = tmp_path / "broken.hex"
    bad_file.write_text("not_a_color_line\n", encoding="utf-8")
    with pytest.raises(PaletteFileError):
        load_palette_file(bad_file)

    with ComputeEngine(resolution=(128, 128)) as eng:
        # 1. Color Ramp with imported .hex Lospec palette (stepped bands -> exact 4 colors)
        s_ramp = LayerStack(resolution=(128, 128))
        s_ramp.add_layer(Layer("perlin_fbm", seed=42, params={"scale": 4.0, "contrast": 1.6}))
        s_ramp.add_layer(
            Layer(
                "color_ramp",
                params={
                    "palette_preset": len(BUILTIN_RAMPS),  # Custom
                    "palette_path": str(hex_path),
                    "interpolation": 1,  # Stepped bands
                },
            )
        )
        out_ramp = eng.render_to_numpy(s_ramp)
        u8_ramp = np.rint(np.clip(out_ramp[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        uniq_ramp = np.unique(u8_ramp.reshape(-1, 3), axis=0)
        assert 2 <= len(uniq_ramp) <= 4

        # 2. Pixel Art quantization using imported .gpl Lospec palette
        s_px = LayerStack(resolution=(64, 64))
        s_px.add_layer(Layer("perlin_fbm", seed=55, params={"scale": 4.0, "contrast": 1.5}))
        s_px.add_layer(
            Layer(
                "pixel_art",
                params={
                    "pixel_resolution": 0,
                    "dither_mode": 2,
                    "dither_strength": 0.75,
                    "palette_mode": 6,  # Custom (.hex/.gpl/.pal)
                    "palette_path": str(gpl_path),
                },
            )
        )
        out_px = eng.render_to_numpy(s_px)
        u8_px = np.rint(np.clip(out_px[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        uniq_px = np.unique(u8_px.reshape(-1, 3), axis=0)
        assert 2 <= len(uniq_px) <= 4
        # Every rendered pixel must match one of the exact 4 colors in cyber4.gpl
        allowed = {
            tuple(int(round(c * 255)) for c in rgb) for rgb in p_gpl.colors
        }
        for color_row in uniq_px:
            assert tuple(int(v) for v in color_row) in allowed


def test_svg_mask_embossed_badge_and_worn_decal(tmp_path: Path) -> None:
    """SVG vector layer rasterizes at high res and generates Crisp Mask, Embossed Badge Height/Normal, and Worn Decal."""
    svg_path = tmp_path / "mkc_badge.svg"
    svg_path.write_text(SAMPLE_BADGE_SVG, encoding="utf-8")

    with ComputeEngine(resolution=(256, 256)) as eng:
        # 1. Empty path renders clean placeholder
        s_empty = LayerStack(resolution=(128, 128))
        s_empty.add_layer(Layer("svg_mask", params={"svg_path": ""}))
        assert np.isfinite(eng.render_to_numpy(s_empty)).all()

        # 2. Embossed Badge Height -> Scharr Normal map has strong bevelled edges
        s_badge = LayerStack(resolution=(256, 256))
        svg_layer = Layer(
            "svg_mask",
            seed=19,
            params={
                "svg_path": str(svg_path),
                "output_mode": 1,  # Embossed Badge (Height)
                "scale": 0.85,
                "bevel_width": 14,
                "bevel_curve": 0.85,
                "emboss_height": 0.95,
                "wear_amount": 0.0,
            },
        )
        s_badge.add_layer(svg_layer)
        height = eng.render_to_numpy(s_badge)[..., 0]
        assert float(height.min()) < 0.02
        assert float(height.max()) > 0.85

        maps = eng.derive_pbr(s_badge, PBRSettings(normal_strength=6.0, ao_strength=1.4))
        normal = maps.normal.read_numpy()
        assert float(normal[..., 0].std()) > 0.04

        # 3. Worn Decal mode with edge wear produces transparent exterior & chipped edges
        svg_layer.set_params({"output_mode": 2, "wear_amount": 0.0})
        clean_alpha = eng.render_to_numpy(s_badge)[..., 3]
        svg_layer.set_params({"output_mode": 2, "wear_amount": 0.55})
        worn_out = eng.render_to_numpy(s_badge)
        worn_alpha = worn_out[..., 3]

        assert float(worn_alpha.min()) < 0.02
        assert float(worn_alpha.max()) > 0.95
        # Edge wear removes measurable alpha area from the clean vector silhouette
        assert float(worn_alpha.mean()) < float(clean_alpha.mean()) - 0.03

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        eng.save_png(s_badge, OUTPUT_DIR / "phase5_svg_worn_decal.png")


def test_preset_library_builtins_and_user_crud(tmp_path: Path) -> None:
    """All built-in presets render cleanly with thumbnails, and user presets save/load/delete."""
    assert len(BUILTIN_PRESETS) >= 6
    names = {p.name for p in BUILTIN_PRESETS}
    assert "Paslı Metal" in names
    assert "64×64 Piksel Çimen" in names
    assert "Yıpranmış Afiş Kağıdı" in names

    with ComputeEngine(resolution=(128, 128)) as eng:
        for preset in BUILTIN_PRESETS:
            thumb = render_preset_thumbnail(eng, preset, size=(96, 96))
            assert thumb.dtype == np.uint8
            assert thumb.ndim == 3 and thumb.shape[2] == 4
            assert float(thumb[..., :3].std()) > 3.0

    # User preset save / reload / delete lifecycle
    doc = create_default_project(resolution=(256, 256))
    saved = save_user_preset(
        "My Custom Granite",
        "Özel",
        doc.stack,
        PBRSettings(metallic=0.35),
        user_dir=tmp_path,
    )
    assert saved.file_path is not None and saved.file_path.is_file()
    loaded = load_user_presets(user_dir=tmp_path)
    assert len(loaded) == 1
    assert loaded[0].name == "My Custom Granite"
    assert loaded[0].pbr["metallic"] == pytest.approx(0.35)

    assert delete_user_preset(loaded[0]) is True
    assert load_user_presets(user_dir=tmp_path) == []


def test_batch_seed_exporter_distinct_variations(tmp_path: Path) -> None:
    """Batch Seed generates N distinct seed variations without mutating the source LayerStack."""
    doc = create_default_project(resolution=(128, 128))
    pbr = PBRSettings.from_dict(doc.metadata.get("pbr"))
    orig_seeds = [l.seed for l in doc.stack.layers]

    progress_ticks: list[tuple[int, int]] = []
    with ComputeEngine(resolution=(128, 128)) as eng:
        res = export_batch_seeds(
            eng,
            doc.stack,
            pbr,
            BatchSeedConfig(
                output_dir=tmp_path / "batch_flat",
                base_name="rock",
                count=6,
                start_seed_offset=10,
                seed_step=7,
                resolution=(128, 128),
                export_format=ExportFormat.PNG_8,
                preset_id="graphic_overlay",
                subfolder_per_variation=False,
            ),
            progress_cb=lambda cur, tot, _s: progress_ticks.append((cur, tot)),
        )

        assert res.variation_count == 6
        assert len(res.files) == 6
        assert len(progress_ticks) == 6
        assert progress_ticks[-1] == (6, 6)
        # Interactive stack must never be mutated
        assert [l.seed for l in doc.stack.layers] == orig_seeds

        # Verify consecutive variations are genuinely distinct images
        imgs = [np.asarray(Image.open(f.path), dtype=np.float32) for f in res.files]
        for i in range(len(imgs) - 1):
            assert float(np.mean(np.abs(imgs[i] - imgs[i + 1]))) > 8.0

        # Multi-map PBR ORM batch with per-variation subfolders
        res_pbr = export_batch_seeds(
            eng,
            doc.stack,
            pbr,
            BatchSeedConfig(
                output_dir=tmp_path / "batch_orm",
                base_name="rock",
                count=3,
                resolution=(128, 128),
                export_format=ExportFormat.PNG_8,
                preset_id="unreal_orm",
                subfolder_per_variation=True,
            ),
        )
        assert len(res_pbr.files) == 12  # 3 variations x 4 maps
        assert (tmp_path / "batch_orm" / "v01_s0" / "rock_ORM.png").is_file()
        assert (tmp_path / "batch_orm" / "v03_s2" / "rock_Normal.png").is_file()


def test_phase5_ui_presets_dragdrop_svg_batch_and_screenshots(tmp_path: Path) -> None:
    """End-to-end UI test for Preset tab, user preset save, Lospec & SVG drag-drop, and Batch Seed dialog."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.theme import apply_blueprint_theme
    from ui.viewport import ViewportMode

    qapp = QApplication.instance()
    if qapp is None:
        qapp = QApplication([APP_ID])
    apply_blueprint_theme(qapp)

    window = MainWindow(document=create_default_project(resolution=(512, 512)))
    window._skip_close_prompt = True
    window.layer_panel.preset_panel.user_presets_dir = tmp_path / "user_presets"
    window.show()
    qapp.processEvents()

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Switch Left Panel to Presets tab -> applies 'Paslı Metal' on 3D PBR Sphere + capture screenshot
        window.layer_panel.set_active_tab(1)
        qapp.processEvents()
        presets = window.layer_panel.preset_panel.all_presets()
        assert len(presets) >= 6

        rusted = next(p for p in presets if p.preset_id == "rusted_metal")
        window.apply_preset(rusted)
        window.viewport.set_mode(ViewportMode.PBR_3D)
        qapp.processEvents()
        window.grab().save(str(OUTPUT_DIR / "phase5_ui_presets_tab.png"))

        # Save user custom preset and confirm it persists into user_presets dir
        saved_preset = window.save_current_as_preset("Benim Metalim")
        assert saved_preset.file_path is not None and saved_preset.file_path.is_file()

        # Apply 64x64 Pixel Grass preset -> resolution locks to 64x64
        grass = next(p for p in presets if p.preset_id == "pixel_grass_64")
        window.apply_preset(grass)
        assert window.document.stack.resolution == (64, 64)

        # 2. Simulate drag-and-drop of a Lospec .hex palette onto MainWindow
        hex_path, _, _, _ = _write_sample_palettes(tmp_path)
        assert window.handle_dropped_file(hex_path) is True
        assert any(l.get_param("palette_path") == str(hex_path) for l in window.document.stack.layers if "palette_path" in l.params)

        # 3. Simulate drag-and-drop of an .svg badge file onto MainWindow -> Embossed 3D PBR Cube screenshot
        window.action_new_project()
        window.layer_panel.set_active_tab(0)
        svg_path = tmp_path / "mkc_badge.svg"
        svg_path.write_text(SAMPLE_BADGE_SVG, encoding="utf-8")
        assert window.handle_dropped_file(svg_path) is True
        svg_layer = window.document.stack[-1]
        assert svg_layer.layer_type == "svg_mask"
        svg_layer.set_params({"output_mode": 1, "bevel_width": 16, "wear_amount": 0.15})
        window.pbr_settings.normal_strength = 7.0
        window.pbr_settings.metallic = 0.85
        window.pbr_settings.roughness_base = 0.32
        window.pbr_settings.albedo_tint_strength = 0.85
        window.pbr_settings.albedo_color_dark = (0.07, 0.08, 0.10)
        window.pbr_settings.albedo_color_light = (0.92, 0.42, 0.10)
        window._pbr_dirty = True
        window.viewport.set_mode(ViewportMode.PBR_3D)
        window.viewport.viewport3d.set_mesh(PreviewMesh.CUBE)
        window.render_now()
        qapp.processEvents()
        window.grab().save(str(OUTPUT_DIR / "phase5_ui_svg_badge.png"))

        # 4. Batch Seed Dialog screenshot & execution
        batch_dlg = window.create_batch_dialog(default_dir=tmp_path / "ui_batch_out")
        batch_dlg.count_spin.setValue(4)
        batch_dlg.show()
        qapp.processEvents()
        batch_dlg.grab().save(str(OUTPUT_DIR / "phase5_ui_batch_dialog.png"))
        batch_res = batch_dlg.run_batch()
        assert batch_res.variation_count == 4
        assert len(batch_res.files) == 4
        batch_dlg.close()

        for fname in (
            "phase5_ui_presets_tab.png",
            "phase5_ui_svg_badge.png",
            "phase5_ui_batch_dialog.png",
        ):
            assert (OUTPUT_DIR / fname).stat().st_size > 15_000
    finally:
        window.close()
        qapp.processEvents()
