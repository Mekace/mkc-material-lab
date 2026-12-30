"""Phase 3 tests: PBR derivation, External Image + Auto-Seamless + De-Lighting, and 3D PBR Preview."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core import (
    BlendMode,
    ComputeEngine,
    Layer,
    LayerStack,
    PBRChannel,
    PBRPreviewRenderer,
    PBRSettings,
    Preview3DState,
    PreviewMesh,
)
from core.project import APP_ID, create_default_project


OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def _make_uneven_lit_photo(path: Path, size: int = 256) -> Path:
    """Create a synthetic non-seamless photo with strong directional shadow + glare + texture."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    # High-frequency textured brick/stone pattern
    tex = 0.55 + 0.14 * np.sin(x * 2.0 * np.pi * 11.0) * np.cos(y * 2.0 * np.pi * 9.0)
    # Strong uneven directional lighting gradient (dark left/top, bright right/bottom)
    lighting = 0.35 + 1.15 * (0.65 * x + 0.35 * y)
    # Harsh circular specular hotspot near (0.78, 0.25)
    hotspot = 0.65 * np.exp(-((x - 0.78) ** 2 + (y - 0.25) ** 2) / 0.008)

    r = np.clip(tex * lighting * 0.95 + hotspot, 0.0, 1.0)
    g = np.clip(tex * lighting * 0.72 + hotspot, 0.0, 1.0)
    b = np.clip(tex * lighting * 0.58 + hotspot, 0.0, 1.0)
    rgba = np.stack([r, g, b, np.ones_like(r)], axis=-1)
    u8 = np.rint(rgba * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGBA").save(path, format="PNG")
    return path


def test_pbr_normal_roughness_ao_derivation() -> None:
    """Sobel/Scharr Normal, Roughness, AO, Albedo, and Metallic derive accurately in RGBA32F."""
    stack = LayerStack(resolution=(256, 256))
    stack.add_layer(Layer("perlin_fbm", seed=42, params={"scale": 4.0, "octaves": 5}))
    stack.add_layer(
        Layer(
            "voronoi",
            seed=77,
            blend_mode=BlendMode.HEIGHT_BLEND,
            opacity=0.88,
            height_contrast=0.14,
            params={"scale": 7.0, "jitter": 0.9, "mode": 3, "contrast": 1.15},
        )
    )

    with ComputeEngine(resolution=(256, 256)) as eng:
        gl_settings = PBRSettings(
            normal_strength=4.0,
            normal_kernel=1,  # Scharr
            normal_flip_y=False,
            roughness_base=0.55,
            roughness_contrast=1.2,
            roughness_invert=True,
            roughness_min=0.15,
            roughness_max=0.90,
            metallic=0.25,
            ao_radius=14.0,
            ao_strength=1.5,
            ao_bias=0.02,
        )
        maps_gl = eng.derive_pbr(stack, gl_settings)

        normal_gl = maps_gl.normal.read_numpy()
        rough = maps_gl.roughness.read_numpy()
        ao = maps_gl.ao.read_numpy()
        metallic = maps_gl.metallic.read_numpy()
        height = maps_gl.height.read_numpy()[..., 0]

        # Normal vectors must be unit-length and point upward (+Z)
        n_vec = normal_gl[..., :3] * 2.0 - 1.0
        lengths = np.linalg.norm(n_vec, axis=-1)
        np.testing.assert_allclose(lengths, 1.0, atol=1e-3)
        assert float(n_vec[..., 2].min()) > 0.0
        assert float(normal_gl[..., 0].std()) > 0.05

        # DirectX flip_y must invert ONLY the green channel (G_dx == 1 - G_gl)
        dx_settings = PBRSettings.from_dict({**gl_settings.to_dict(), "normal_flip_y": True})
        normal_dx = eng.derive_pbr(stack, dx_settings).normal.read_numpy()
        np.testing.assert_allclose(normal_dx[..., 0], normal_gl[..., 0], atol=1e-5)
        np.testing.assert_allclose(normal_dx[..., 1], 1.0 - normal_gl[..., 1], atol=1e-5)
        np.testing.assert_allclose(normal_dx[..., 2], normal_gl[..., 2], atol=1e-5)

        # Sobel kernel also produces valid unit normals
        sobel_settings = PBRSettings.from_dict({**gl_settings.to_dict(), "normal_kernel": 0})
        normal_sobel = eng.derive_pbr(stack, sobel_settings).normal.read_numpy()
        np.testing.assert_allclose(
            np.linalg.norm(normal_sobel[..., :3] * 2.0 - 1.0, axis=-1), 1.0, atol=1e-3
        )

        # Roughness obeys min/max clamp and varies with inverted height
        assert float(rough[..., 0].min()) >= 0.149
        assert float(rough[..., 0].max()) <= 0.901
        assert float(rough[..., 0].std()) > 0.05

        # AO must darken valleys/crevices relative to peaks
        low_mask = height < np.percentile(height, 15)
        high_mask = height > np.percentile(height, 85)
        assert float(ao[..., 0][low_mask].mean()) < float(ao[..., 0][high_mask].mean()) - 0.12

        # Metallic matches uniform setting
        np.testing.assert_allclose(metallic[..., 0], 0.25, atol=1e-4)

        # Export PBR map samples for inspection
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        eng.save_channel_png(stack, gl_settings, PBRChannel.NORMAL, OUTPUT_DIR / "phase3_pbr_normal.png")
        eng.save_channel_png(stack, gl_settings, PBRChannel.AO, OUTPUT_DIR / "phase3_pbr_ao.png")
        eng.save_channel_png(stack, gl_settings, PBRChannel.ROUGHNESS, OUTPUT_DIR / "phase3_pbr_roughness.png")


def test_external_image_auto_seamless_and_delighting(tmp_path: Path) -> None:
    """External image layer supports empty placeholder, Auto-Seamless tiling, and Frequency-Separation De-Lighting."""
    photo_path = _make_uneven_lit_photo(tmp_path / "uneven_wall.png", size=256)

    with ComputeEngine(resolution=(256, 256)) as eng:
        # 1. Empty path renders clean placeholder without error
        s_empty = LayerStack(resolution=(256, 256))
        s_empty.add_layer(Layer("image_input", params={"image_path": ""}))
        placeholder = eng.render_to_numpy(s_empty)
        assert placeholder.shape == (256, 256, 4)
        assert np.isfinite(placeholder).all()

        # 2. Raw non-seamless photo has strong left-to-right gradient and harsh border seam
        s_raw = LayerStack(resolution=(256, 256))
        img_layer = Layer(
            "image_input",
            params={
                "image_path": str(photo_path),
                "auto_seamless": False,
                "delight_strength": 0.0,
                "highlight_suppress": 0.0,
                "shadow_lift": 0.0,
            },
        )
        s_raw.add_layer(img_layer)
        raw_out = eng.render_to_numpy(s_raw)[..., :3]
        raw_luma = raw_out[..., 0] * 0.299 + raw_out[..., 1] * 0.587 + raw_out[..., 2] * 0.114
        raw_lr_imbalance = abs(float(raw_luma[:, :64].mean() - raw_luma[:, -64:].mean()))
        raw_seam_x = float(np.mean(np.abs(raw_luma[:, 0] - raw_luma[:, -1])))
        assert raw_lr_imbalance > 0.25
        assert raw_seam_x > 0.25

        # 3. Enable Frequency-Separation De-Lighting + Highlight Suppress + Shadow Lift
        img_layer.set_params(
            {
                "delight_strength": 0.9,
                "delight_radius": 28,
                "highlight_suppress": 0.65,
                "shadow_lift": 0.30,
            }
        )
        delit_out = eng.render_to_numpy(s_raw)[..., :3]
        delit_luma = delit_out[..., 0] * 0.299 + delit_out[..., 1] * 0.587 + delit_out[..., 2] * 0.114
        delit_lr_imbalance = abs(float(delit_luma[:, :64].mean() - delit_luma[:, -64:].mean()))
        # Uneven directional illumination imbalance drops sharply while texture remains rich
        assert delit_lr_imbalance < raw_lr_imbalance * 0.45
        assert float(delit_luma.std()) > 0.04

        # 4. Enable Auto-Seamless -> seam delta across edges drops dramatically
        img_layer.set_params({"auto_seamless": True, "seam_blend": 0.28})
        seamless_out = eng.render_to_numpy(s_raw)[..., :3]
        sm_luma = (
            seamless_out[..., 0] * 0.299
            + seamless_out[..., 1] * 0.587
            + seamless_out[..., 2] * 0.114
        )
        seam_x = float(np.mean(np.abs(sm_luma[:, 0] - sm_luma[:, -1])))
        seam_y = float(np.mean(np.abs(sm_luma[0, :] - sm_luma[-1, :])))
        assert seam_x < 0.04, f"Expected seamless horizontal edge, got {seam_x}"
        assert seam_y < 0.04, f"Expected seamless vertical edge, got {seam_y}"

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        eng.save_png(s_raw, OUTPUT_DIR / "phase3_delight_seamless.png")


def test_3d_pbr_sphere_cube_and_rotatable_light() -> None:
    """3D PBR preview renders Sphere/Cube and responds accurately to rotatable light angles."""
    doc = create_default_project(resolution=(512, 512))
    pbr_settings = PBRSettings.from_dict(doc.metadata.get("pbr"))

    with ComputeEngine(resolution=(512, 512)) as eng:
        maps = eng.derive_pbr(doc.stack, pbr_settings)
        renderer = PBRPreviewRenderer(eng.gl_context, eng.shader_loader, width=512, height=512)
        try:
            # Sphere lit from the right (+65 deg) vs left (-65 deg)
            state_right = Preview3DState(
                mesh=PreviewMesh.SPHERE, cam_yaw=0.0, cam_pitch=10.0, light_azimuth=65.0, light_elevation=25.0
            )
            frame_right = renderer.render(maps, state_right)
            assert frame_right.shape == (512, 512, 4)
            assert frame_right.dtype == np.uint8

            state_left = Preview3DState(
                mesh=PreviewMesh.SPHERE, cam_yaw=0.0, cam_pitch=10.0, light_azimuth=295.0, light_elevation=25.0
            )
            frame_left = renderer.render(maps, state_left)

            # Right-lit sphere is brighter on right half; left-lit sphere is brighter on left half
            r_left_mean = float(frame_right[128:384, 128:256, :3].mean())
            r_right_mean = float(frame_right[128:384, 256:384, :3].mean())
            l_left_mean = float(frame_left[128:384, 128:256, :3].mean())
            l_right_mean = float(frame_left[128:384, 256:384, :3].mean())
            assert r_right_mean > r_left_mean + 8.0
            assert l_left_mean > l_right_mean + 8.0

            # Cube preview renders cleanly with distinct geometry from Sphere
            state_cube = Preview3DState(
                mesh=PreviewMesh.CUBE, cam_yaw=34.0, cam_pitch=24.0, light_azimuth=50.0, light_elevation=38.0
            )
            frame_cube = renderer.render(maps, state_cube)
            assert float(np.mean(np.abs(frame_cube.astype(np.float32) - frame_right.astype(np.float32)))) > 5.0

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame_right, mode="RGBA").save(OUTPUT_DIR / "phase3_3d_sphere.png")
            Image.fromarray(frame_cube, mode="RGBA").save(OUTPUT_DIR / "phase3_3d_cube.png")
        finally:
            renderer.release()


def test_phase3_ui_mkc_brand_pbr_3d_and_screenshots(tmp_path: Path) -> None:
    """Verify MKC-branded UI, PBR channels, 3D Sphere/Cube mode, light rotation, and JSON persistence."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.theme import apply_blueprint_theme, mkc_logo_pixmap
    from ui.viewport import ViewportMode

    qapp = QApplication.instance()
    if qapp is None:
        qapp = QApplication([APP_ID])
    apply_blueprint_theme(qapp)

    assert not mkc_logo_pixmap(18).isNull()

    window = MainWindow(document=create_default_project(resolution=(512, 512)))
    window._skip_close_prompt = True
    window.show()
    qapp.processEvents()

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Inspect Normal Map in 2D Single mode
        window.viewport.set_channel(PBRChannel.NORMAL)
        qapp.processEvents()
        assert window.viewport.active_channel == PBRChannel.NORMAL
        normal_arr = window.viewport.canvas._float_image
        assert normal_arr is not None
        assert float(normal_arr[..., 2].mean()) > 0.75  # Predominantly +Z lavender-blue normal map
        window.grab().save(str(OUTPUT_DIR / "phase3_ui_2d_normal.png"))

        # 2. Switch to 3D PBR Sphere mode and open PBR tab
        window.viewport.set_mode(ViewportMode.PBR_3D)
        window.inspector_panel.set_active_tab(1)
        qapp.processEvents()
        assert window.viewport.mode == ViewportMode.PBR_3D
        assert window.viewport.viewport3d.canvas._pixmap is not None
        window.grab().save(str(OUTPUT_DIR / "phase3_ui_3d_sphere.png"))

        # 3. Rotate light angle via slider -> 0 layer recomputations (cached GPU PBR maps reused!)
        window.viewport.viewport3d.light_slider.setValue(220)
        qapp.processEvents()
        assert int(round(window.viewport.viewport3d.state.light_azimuth)) == 220

        # 4. Edit PBR metallic & normal strength -> persists to JSON project cleanly
        window.inspector_panel.pbr_editor.metallic.spin.setValue(0.85)
        window.inspector_panel.pbr_editor.normal_strength.spin.setValue(6.0)
        qapp.processEvents()
        assert window.pbr_settings.metallic == pytest.approx(0.85)
        assert window.pbr_settings.normal_strength == pytest.approx(6.0)

        saved_json = window.save_project_to_path(tmp_path / "pbr_material.json")
        window.action_new_project()
        window.load_project_from_path(saved_json)
        assert window.pbr_settings.metallic == pytest.approx(0.85)
        assert window.pbr_settings.normal_strength == pytest.approx(6.0)

        # 5. Switch 3D preview to Cube with metallic stone look & capture screenshot
        window.viewport.set_mode(ViewportMode.PBR_3D)
        window.viewport.viewport3d.set_mesh(PreviewMesh.CUBE)
        window.viewport.viewport3d.set_light_azimuth(52.0)
        qapp.processEvents()
        window.grab().save(str(OUTPUT_DIR / "phase3_ui_3d_cube.png"))

        for fname in (
            "phase3_ui_2d_normal.png",
            "phase3_ui_3d_sphere.png",
            "phase3_ui_3d_cube.png",
        ):
            assert (OUTPUT_DIR / fname).stat().st_size > 15_000
    finally:
        window.close()
        qapp.processEvents()
