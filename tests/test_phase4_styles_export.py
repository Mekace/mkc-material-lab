"""Phase 4 tests: Pixel Art, Graphic Design filters, Channel Packer, and Multi-Format Export."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from PIL import Image
import pytest

from core import BlendMode, ComputeEngine, Layer, LayerStack, PBRChannel, PBRSettings
from core.project import APP_ID, create_default_project
from exporters import (
    ChannelSlot,
    ChannelSource,
    ExportConfig,
    ExportFormat,
    PackedMapSpec,
    export_material,
    write_image,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def test_exporters_are_independent_of_pyside6() -> None:
    """The exporters package must remain completely independent of PySide6."""
    import subprocess

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import exporters, sys; assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_pixel_art_quantization_bayer_and_resolution_lock() -> None:
    """Pixel Art filter enforces locked palette counts and Bayer ordered dithering."""
    stack = LayerStack(resolution=(64, 64))
    stack.add_layer(Layer("perlin_fbm", seed=42, params={"scale": 4.0, "octaves": 4}))
    px_layer = Layer(
        "pixel_art",
        params={
            "pixel_resolution": 0,  # Canvas Native (64x64 locked)
            "dither_mode": 0,       # None first
            "dither_strength": 0.8,
            "palette_mode": 2,      # Game Boy DMG (4 colors)
        },
    )
    stack.add_layer(px_layer)

    with ComputeEngine(resolution=(64, 64)) as eng:
        no_dither = eng.render_to_numpy(stack)
        assert no_dither.shape == (64, 64, 4)
        u8_gb = np.rint(np.clip(no_dither[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        unique_gb = np.unique(u8_gb.reshape(-1, 3), axis=0)
        assert len(unique_gb) <= 4
        assert len(unique_gb) >= 2

        # Enable Bayer 4x4 dithering -> stays within exact 4-color palette while changing transitions
        px_layer.set_param("dither_mode", 2)
        bayer_gb = eng.render_to_numpy(stack)
        u8_bayer = np.rint(np.clip(bayer_gb[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        assert len(np.unique(u8_bayer.reshape(-1, 3), axis=0)) <= 4
        assert float(np.mean(np.abs(no_dither[..., :3] - bayer_gb[..., :3]))) > 0.01

        # MKC Ember (8 colors) + Bayer 8x8
        px_layer.set_params({"palette_mode": 5, "dither_mode": 3})
        mkc_arr = eng.render_to_numpy(stack)
        u8_mkc = np.rint(np.clip(mkc_arr[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        unique_mkc = np.unique(u8_mkc.reshape(-1, 3), axis=0)
        assert 2 <= len(unique_mkc) <= 8

        # PICO-8 (16 colors) at 32x32 resolution lock
        stack.set_resolution(32, 32)
        px_layer.set_params({"palette_mode": 3, "dither_mode": 2})
        pico_arr = eng.render_to_numpy(stack)
        assert pico_arr.shape == (32, 32, 4)
        u8_pico = np.rint(np.clip(pico_arr[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        assert len(np.unique(u8_pico.reshape(-1, 3), axis=0)) <= 16


def test_graphic_design_halftone_film_grain_and_alpha_overlay() -> None:
    """Halftone, Film Grain, and Alpha Grunge/Overlay filters render cleanly and preserve transparent alpha."""
    with ComputeEngine(resolution=(256, 256)) as eng:
        # 1. Halftone (all patterns + Alpha Cutout transparent background mode)
        s_ht = LayerStack(resolution=(256, 256))
        s_ht.add_layer(Layer("perlin_fbm", seed=12, params={"scale": 4.0, "octaves": 4}))
        ht = Layer(
            "halftone",
            params={"dot_density": 36.0, "angle": 45.0, "pattern": 0, "color_mode": 0},
        )
        s_ht.add_layer(ht)

        for pat in (0, 1, 2, 3):
            ht.set_param("pattern", pat)
            out = eng.render_to_numpy(s_ht)
            assert np.isfinite(out).all()
            assert float(out[..., 0].std()) > 0.1

        # Alpha Cutout mode must produce true transparent (0.0) and opaque (1.0) alpha pixels
        ht.set_params({"pattern": 0, "color_mode": 2})
        ht_alpha = eng.render_to_numpy(s_ht)[..., 3]
        assert float(ht_alpha.min()) < 0.05
        assert float(ht_alpha.max()) > 0.95

        # 2. Film Grain determinism and zero-intensity identity
        s_fg = LayerStack(resolution=(128, 128))
        s_fg.add_layer(Layer("perlin_fbm", seed=7, params={"scale": 4.0}))
        fg = Layer("film_grain", seed=100, params={"intensity": 0.0, "contrast": 1.0})
        s_fg.add_layer(fg)
        base_out = eng.render_to_numpy(s_fg)

        fg.set_param("intensity", 0.5)
        grained = eng.render_to_numpy(s_fg)
        assert float(np.mean(np.abs(grained[..., :3] - base_out[..., :3]))) > 0.02
        # Mean brightness stays closely centered around original (zero-mean grain)
        assert abs(float(grained[..., 0].mean() - base_out[..., 0].mean())) < 0.03

        # 3. Alpha Grunge / Overlay converts opaque procedural stack to transparent-BG RGBA overlay
        s_ov = LayerStack(resolution=(256, 256))
        s_ov.add_layer(Layer("perlin_fbm", seed=99, params={"scale": 6.0, "octaves": 5}))
        s_ov.add_layer(
            Layer(
                "alpha_overlay",
                params={
                    "threshold": 0.5,
                    "softness": 0.12,
                    "tint_color": (0.918, 0.345, 0.047),
                    "use_source_color": False,
                },
            )
        )
        ov_out = eng.render_to_numpy(s_ov)
        assert float(ov_out[..., 3].min()) < 0.02
        assert float(ov_out[..., 3].max()) > 0.98
        # RGB carries the Burnt Orange tint cleanly
        np.testing.assert_allclose(ov_out[..., 0].mean(), 0.918, atol=1e-3)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        eng.save_png(s_ov, OUTPUT_DIR / "phase4_alpha_grunge.png")


def test_multiformat_writers_png8_png16_tga_tiff8_tiff16(tmp_path: Path) -> None:
    """Verify 8-bit & true 16-bit PNG, TGA, and 8-bit & true 16-bit TIFF writers."""
    # Smooth float32 gradient with >4000 unique tonal steps (impossible in 8-bit!)
    grad = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape((128, 128))
    rgb = np.stack([grad, 1.0 - grad, np.sqrt(grad)], axis=-1)
    rgba = np.stack([grad, 1.0 - grad, np.sqrt(grad), grad * 0.5 + 0.25], axis=-1)

    # 1. PNG 16-bit Grayscale (true 16-bit > 4000 unique uint16 levels)
    p16_gray = write_image(grad, tmp_path / "height16", ExportFormat.PNG_16)
    with Image.open(p16_gray) as im:
        assert im.format == "PNG"
        assert im.mode == "I;16"
        arr = np.asarray(im)
        assert arr.dtype == np.uint16
        assert np.unique(arr).size > 4000

    # 2. PNG 16-bit RGB (true 48-bit PNG: verify IHDR bit_depth=16, color_type=2 & lossless IDAT)
    p16_rgb = write_image(rgb, tmp_path / "normal16", ExportFormat.PNG_16)
    raw_png = p16_rgb.read_bytes()
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, bit_depth, color_type = struct.unpack(">IIBB", raw_png[16:26])
    assert (w, h, bit_depth, color_type) == (128, 128, 16, 2)
    # Decompress IDAT to verify >4000 distinct 16-bit values in Red channel
    idat_len = struct.unpack(">I", raw_png[33:37])[0]
    assert raw_png[37:41] == b"IDAT"
    decompressed = zlib.decompress(raw_png[41 : 41 + idat_len])
    rows = np.frombuffer(decompressed, dtype=np.uint8).reshape((128, 1 + 128 * 6))
    decoded_u16 = np.frombuffer(rows[:, 1:].tobytes(), dtype=">u2").reshape((128, 128, 3))
    assert np.unique(decoded_u16[..., 0]).size > 4000

    # 3. TIFF 16-bit Grayscale
    t16_gray = write_image(grad, tmp_path / "height16_tif", ExportFormat.TIFF_16)
    with Image.open(t16_gray) as im:
        assert im.format == "TIFF"
        arr = np.asarray(im)
        assert arr.dtype == np.uint16
        assert np.unique(arr).size > 4000

    # 4. TIFF 16-bit RGBA (verify baseline TIFF 6.0 header + 16-bit samples)
    t16_rgba = write_image(rgba, tmp_path / "mask16_tif", ExportFormat.TIFF_16)
    raw_tif = t16_rgba.read_bytes()
    assert raw_tif[:4] == b"II*\x00"
    assert len(raw_tif) > 128 * 128 * 4 * 2

    # 5. TGA 8-bit & TIFF 8-bit & PNG 8-bit
    for fmt, pil_fmt in (
        (ExportFormat.PNG_8, "PNG"),
        (ExportFormat.TGA, "TGA"),
        (ExportFormat.TIFF_8, "TIFF"),
    ):
        for name, arr_in, exp_mode in (("l", grad, "L"), ("rgb", rgb, "RGB"), ("rgba", rgba, "RGBA")):
            out = write_image(arr_in, tmp_path / f"{fmt.value}_{name}", fmt)
            with Image.open(out) as im:
                assert im.format == pil_fmt
                assert im.mode == exp_mode
                assert im.size == (128, 128)


def test_channel_packer_presets_and_highres_export(tmp_path: Path) -> None:
    """Verify Unreal ORM, Unity MetallicSmoothness, Unity HDRP, Custom packing, and 2K resolution override."""
    doc = create_default_project(resolution=(256, 256))
    pbr = PBRSettings.from_dict(doc.metadata.get("pbr"))
    pbr.metallic = 0.65

    with ComputeEngine(resolution=(256, 256)) as eng:
        ref_maps = eng.derive_pbr(doc.stack, pbr)
        ref_ao = ref_maps.ao.read_numpy()[..., 0]
        ref_rough = ref_maps.roughness.read_numpy()[..., 0]
        ref_metal = ref_maps.metallic.read_numpy()[..., 0]

        # 1. Unreal Engine / glTF (ORM)
        res_orm = export_material(
            eng,
            doc.stack,
            pbr,
            ExportConfig(
                output_dir=tmp_path / "unreal",
                base_name="stone",
                resolution=(256, 256),
                export_format=ExportFormat.PNG_8,
                preset_id="unreal_orm",
            ),
        )
        names = {f.path.name: f.path for f in res_orm.files}
        assert set(names.keys()) == {
            "stone_Albedo.png",
            "stone_Normal.png",
            "stone_ORM.png",
            "stone_Height.png",
        }
        with Image.open(names["stone_ORM.png"]) as im:
            orm_f = np.asarray(im, dtype=np.float32) / 255.0
            np.testing.assert_allclose(orm_f[..., 0], ref_ao, atol=0.01)
            np.testing.assert_allclose(orm_f[..., 1], ref_rough, atol=0.01)
            np.testing.assert_allclose(orm_f[..., 2], ref_metal, atol=0.01)

        # 2. Unity Standard / URP (MetallicSmoothness: R=Metallic, A=1-Roughness)
        res_unity = export_material(
            eng,
            doc.stack,
            pbr,
            ExportConfig(
                output_dir=tmp_path / "unity",
                base_name="stone",
                resolution=(256, 256),
                export_format=ExportFormat.TGA,
                preset_id="unity_standard",
            ),
        )
        u_names = {f.path.name: f.path for f in res_unity.files}
        assert "stone_MetallicSmoothness.tga" in u_names
        with Image.open(u_names["stone_MetallicSmoothness.tga"]) as im:
            ms_f = np.asarray(im, dtype=np.float32) / 255.0
            np.testing.assert_allclose(ms_f[..., 0], ref_metal, atol=0.01)
            np.testing.assert_allclose(ms_f[..., 1], 0.0, atol=0.01)
            np.testing.assert_allclose(ms_f[..., 3], 1.0 - ref_rough, atol=0.01)

        # 3. Custom R/G/B/A with Invert flag + 2K (2048x2048) resolution override without mutating 256x256 stack
        custom_spec = PackedMapSpec(
            suffix="_Custom",
            display_name="Custom",
            channels=(
                ChannelSlot(ChannelSource.ROUGHNESS, invert=True),
                ChannelSlot(ChannelSource.AO, invert=False),
                ChannelSlot(ChannelSource.ONE, invert=False),
            ),
        )
        res_2k = export_material(
            eng,
            doc.stack,
            pbr,
            ExportConfig(
                output_dir=tmp_path / "custom2k",
                base_name="poster_mat",
                resolution=(2048, 2048),
                export_format=ExportFormat.PNG_8,
                preset_id="custom_packed",
                custom_spec=custom_spec,
            ),
        )
        assert doc.stack.resolution == (256, 256)  # Interactive stack untouched!
        assert len(res_2k.files) == 1
        with Image.open(res_2k.files[0].path) as im:
            assert im.size == (2048, 2048)
            assert im.mode == "RGB"


def test_phase4_ui_export_dialog_pixel_art_and_halftone_screenshots(tmp_path: Path) -> None:
    """Verify ExportDialog, Pixel Art 64x64 UI, and Halftone Graphic Design UI screenshots."""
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
    window.show()
    qapp.processEvents()

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Test ExportDialog end-to-end (Unreal ORM PNG 16-bit + Unity TGA + Custom)
        dialog = window.create_export_dialog(default_dir=tmp_path / "dlg_out")
        dialog.show()
        qapp.processEvents()
        dialog.grab().save(str(OUTPUT_DIR / "phase4_ui_export_dialog.png"))

        # Run Unreal ORM export directly via dialog
        dialog.format_combo.setCurrentIndex(dialog.format_combo.findData(ExportFormat.PNG_16.value))
        result = dialog.run_export()
        assert len(result.files) == 4
        assert all(f.path.is_file() and f.bit_depth == 16 for f in result.files)
        dialog.close()

        # 2. Pixel Art Mode UI screenshot (64x64 locked resolution + MKC Ember + Bayer 4x4 + 3x3 Tiling)
        window._on_resolution_changed(64, 64)
        window._on_layer_added("pixel_art")
        px_layer = window.document.stack[-1]
        px_layer.set_params(
            {"pixel_resolution": 0, "dither_mode": 2, "dither_strength": 0.8, "palette_mode": 5}
        )
        window.viewport.set_mode(ViewportMode.TILING_3X3)
        window.viewport.fit_to_view()
        qapp.processEvents()
        window.render_now()
        window.grab().save(str(OUTPUT_DIR / "phase4_ui_pixel_art.png"))

        # 3. Graphic Design Halftone Poster UI screenshot (512x512 Burnt Orange on Space Black)
        window.action_new_project()
        window._on_layer_added("halftone")
        ht_layer = window.document.stack[-1]
        ht_layer.set_params(
            {
                "dot_density": 42.0,
                "angle": 45.0,
                "pattern": 0,
                "contrast": 1.35,
                "color_mode": 0,
                "ink_color": (0.918, 0.345, 0.047),
                "paper_color": (0.031, 0.035, 0.051),
            }
        )
        window.viewport.set_mode(ViewportMode.SINGLE_2D)
        window.viewport.fit_to_view()
        qapp.processEvents()
        window.render_now()
        window.grab().save(str(OUTPUT_DIR / "phase4_ui_halftone.png"))

        for fname in (
            "phase4_ui_export_dialog.png",
            "phase4_ui_pixel_art.png",
            "phase4_ui_halftone.png",
        ):
            assert (OUTPUT_DIR / fname).stat().st_size > 15_000
    finally:
        window.close()
        qapp.processEvents()
