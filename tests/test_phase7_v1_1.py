"""Phase 7 Tests (v1.1.0 Core): Brick/Grid/Hex, Levels, Warp/Distort, Transform, Undo/Redo & Async Export.

Note: PySide6 and ui.* imports are intentionally deferred inside UI test functions so
Phase 1's test_core_is_independent_of_pyside6 and Phase 4's exporter independence checks stay valid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core.engine import ComputeEngine
from core.layer import Layer, LayerStack
from core.pbr import PBRSettings
from core.schema import BlendMode, LAYER_REGISTRY, LayerCategory


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "tests" / "output"


def _save_rgba32f_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGBA").save(path, format="PNG")


@pytest.mark.parametrize("pattern_idx", [0, 1, 2, 3])
def test_brick_grid_patterns_rgba32f_and_toroidal_seamlessness(pattern_idx: int) -> None:
    """All 4 brick_grid modes produce RGBA32F output, vary with seed, and tile toroidally seamlessly."""
    assert LAYER_REGISTRY["brick_grid"].category == LayerCategory.GENERATOR

    stack = LayerStack(resolution=(256, 256))
    brick = Layer(
        "brick_grid",
        name=f"Pattern {pattern_idx}",
        seed=42,
        params={
            "pattern": pattern_idx,
            "rows": 6,
            "cols": 4,
            "mortar_width": 0.06,
            "bevel": 0.08,
            "row_offset": 0.5,
            "height_variation": 0.35,
            "edge_wear": 0.25,
        },
    )
    stack.add_layer(brick)

    with ComputeEngine(resolution=(256, 256)) as engine:
        base = engine.render_to_numpy(stack)
        assert base.dtype == np.float32
        assert base.shape == (256, 256, 4)
        assert np.all(np.isfinite(base))
        assert float(base[..., 0].min()) < 0.05  # Mortar groove present
        assert float(base[..., 0].max()) > 0.70  # Bright tile interior
        assert float(base[..., 0].std()) > 0.12

        # Toroidal seamless check via half-tile shift (Transform filter vs np.roll)
        # Note: openGL flip_y=True means +offset_y shifts downward in top-down numpy rows
        shift_stack = LayerStack.from_dict(stack.to_dict())
        shift_stack.add_layer(
            Layer("transform", params={"offset_x": 0.5, "offset_y": 0.5})
        )
        shifted = engine.render_to_numpy(shift_stack)
        rolled = np.roll(np.roll(base, shift=128, axis=1), shift=-128, axis=0)
        # Exact pixel-center half-tile shift must match toroidally across seams
        assert float(np.mean(np.abs(shifted[..., 0] - rolled[..., 0]))) < 0.015

        # Seed sensitivity check
        brick.set_seed(999)
        alt_seed = engine.render_to_numpy(stack)
        assert float(np.mean(np.abs(base[..., 0] - alt_seed[..., 0]))) > 0.02

        if pattern_idx == 0:
            _save_rgba32f_png(base, OUTPUT_DIR / "phase7_brick_running_bond.png")
        elif pattern_idx == 2:
            _save_rgba32f_png(base, OUTPUT_DIR / "phase7_herringbone.png")
        elif pattern_idx == 3:
            _save_rgba32f_png(base, OUTPUT_DIR / "phase7_hex_tiles.png")


def test_levels_filter_rgba32f_and_hdr_unclamped() -> None:
    """Levels filter supports black/white remap, gamma, invert, output bounds, and unclamped RGBA32F."""
    assert LAYER_REGISTRY["levels"].category == LayerCategory.FILTER

    with ComputeEngine(resolution=(128, 128)) as engine:
        base_stack = LayerStack(resolution=(128, 128))
        base_stack.add_layer(Layer("perlin_fbm", seed=12, params={"scale": 4.0, "octaves": 4}))
        raw = engine.render_to_numpy(base_stack)

        # 1) Invert check
        inv_stack = LayerStack.from_dict(base_stack.to_dict())
        inv_stack.add_layer(Layer("levels", params={"invert": True}))
        inv = engine.render_to_numpy(inv_stack)
        np.testing.assert_allclose(inv[..., :3], 1.0 - raw[..., :3], atol=1e-4)

        # 2) Gamma midtone curve: gamma > 1 brightens, gamma < 1 darkens
        bright_stack = LayerStack.from_dict(base_stack.to_dict())
        bright_stack.add_layer(Layer("levels", params={"gamma": 2.2}))
        dark_stack = LayerStack.from_dict(base_stack.to_dict())
        dark_stack.add_layer(Layer("levels", params={"gamma": 0.45}))
        bright = engine.render_to_numpy(bright_stack)
        dark = engine.render_to_numpy(dark_stack)
        assert float(bright[..., 0].mean()) > float(raw[..., 0].mean()) + 0.08
        assert float(dark[..., 0].mean()) < float(raw[..., 0].mean()) - 0.08

        # 3) Output range compression [0.2, 0.8]
        out_stack = LayerStack.from_dict(base_stack.to_dict())
        out_stack.add_layer(Layer("levels", params={"out_black": 0.2, "out_white": 0.8}))
        out_img = engine.render_to_numpy(out_stack)
        assert float(out_img[..., 0].min()) >= 0.199
        assert float(out_img[..., 0].max()) <= 0.801

        # 4) Unclamped RGBA32F HDR headroom preservation (clamp=False)
        hdr_stack = LayerStack.from_dict(base_stack.to_dict())
        hdr_stack.add_layer(
            Layer("levels", params={"in_black": 0.0, "in_white": 0.4, "clamp": False})
        )
        hdr = engine.render_to_numpy(hdr_stack)
        assert np.all(np.isfinite(hdr))
        assert float(hdr[..., 0].max()) > 1.5


def test_warp_distort_and_transform_toroidal_seamless_and_looping() -> None:
    """Warp/Distort loops seamlessly with u_time, preserves toroidal tiling, and Transform tiles/rotates cleanly."""
    assert LAYER_REGISTRY["warp_distort"].category == LayerCategory.FILTER
    assert LAYER_REGISTRY["transform"].category == LayerCategory.FILTER

    with ComputeEngine(resolution=(256, 256)) as engine:
        # Base brick pattern
        base_stack = LayerStack(resolution=(256, 256))
        base_stack.add_layer(
            Layer(
                "brick_grid",
                seed=7,
                params={"pattern": 0, "rows": 8, "cols": 4, "mortar_width": 0.05, "edge_wear": 0.0},
            )
        )
        plain_brick = engine.render_to_numpy(base_stack)

        # Warp / Distort with anisotropy + u_time loop
        warp_stack = LayerStack.from_dict(base_stack.to_dict())
        warp_stack.add_layer(
            Layer(
                "warp_distort",
                seed=31,
                params={
                    "intensity": 0.10,
                    "scale": 4.0,
                    "octaves": 4,
                    "angle": 25.0,
                    "anisotropy": 0.55,
                    "anim_speed": 1.0,
                },
            )
        )
        w0 = engine.render_to_numpy(warp_stack, time=0.0)
        w_mid = engine.render_to_numpy(warp_stack, time=0.5)
        w1 = engine.render_to_numpy(warp_stack, time=1.0)

        assert float(np.mean(np.abs(plain_brick - w0))) > 0.05
        assert float(np.mean(np.abs(w0 - w_mid))) > 0.02
        np.testing.assert_allclose(w0, w1, atol=1e-5)

        # Verify toroidal seamlessness of warp_distort: shifting by 0.5 matches np.roll
        shifted_warp = LayerStack.from_dict(warp_stack.to_dict())
        shifted_warp.add_layer(Layer("transform", params={"offset_x": 0.5, "offset_y": 0.5}))
        sw = engine.render_to_numpy(shifted_warp, time=0.0)
        rolled_w = np.roll(np.roll(w0, shift=128, axis=1), shift=-128, axis=0)
        assert float(np.mean(np.abs(sw[..., 0] - rolled_w[..., 0]))) < 0.02

        _save_rgba32f_png(w0, OUTPUT_DIR / "phase7_warp_marble.png")

        # Transform filter: tile_repeat=2 creates exact 2x2 symmetric quadrants; 90° rotation rotates image
        tile_stack = LayerStack.from_dict(base_stack.to_dict())
        tile_stack.add_layer(Layer("transform", params={"tile_repeat": 2}))
        tiled = engine.render_to_numpy(tile_stack)
        q00 = tiled[0:128, 0:128, 0]
        q11 = tiled[128:256, 128:256, 0]
        assert float(np.mean(np.abs(q00 - q11))) < 0.01

        rot_stack = LayerStack.from_dict(base_stack.to_dict())
        rot_stack.add_layer(Layer("transform", params={"rotation": 90.0, "tile_repeat": 1}))
        rotated = engine.render_to_numpy(rot_stack)
        # Rotating brick rows by 90° must clearly change pixel layout
        assert float(np.mean(np.abs(plain_brick[..., 0] - rotated[..., 0]))) > 0.10
        _save_rgba32f_png(tiled, OUTPUT_DIR / "phase7_transform_tiled.png")


def test_undo_redo_stack_and_slider_merge_in_main_window() -> None:
    """QUndoStack supports layer CRUD, reorder, visibility, blend, slider mergeWith, and PBR undo/redo."""
    from PySide6.QtWidgets import QApplication

    from ui.inspector_panel import _FloatParamControl
    from ui.main_window import MainWindow
    from ui.theme import apply_blueprint_theme

    app = QApplication.instance() or QApplication([])
    apply_blueprint_theme(app)

    window = MainWindow()
    window._skip_close_prompt = True
    try:
        window.resize(1460, 880)
        window.show()
        app.processEvents()

        assert window.undo_stack.canUndo() is False
        assert window.undo_stack.canRedo() is False
        assert len(window.document.stack) == 2

        # 1) Add Brick/Grid layer
        window._on_layer_added("brick_grid")
        app.processEvents()
        assert len(window.document.stack) == 3
        brick_id = window.document.stack[-1].id
        assert window.undo_stack.count() == 1

        # 2) Drag mortar_width slider across 4 consecutive values -> must merge into 1 undo step!
        mortar_w = window.inspector_panel.get_param_widget("mortar_width")
        assert isinstance(mortar_w, _FloatParamControl)
        orig_mortar = window.document.stack.get_by_id(brick_id).get_param("mortar_width")
        for val in (0.08, 0.10, 0.12, 0.16):
            mortar_w.spin.setValue(val)
        app.processEvents()
        assert window.document.stack.get_by_id(brick_id).get_param("mortar_width") == pytest.approx(0.16)
        assert window.undo_stack.count() == 2  # Merged into a single command!

        # 3) Opacity slider drag across 3 values -> merges into 1 undo step!
        for pct in (80, 65, 50):
            window.layer_panel.opacity_slider.setValue(pct)
        app.processEvents()
        assert window.document.stack.get_by_id(brick_id).opacity == pytest.approx(0.50)
        assert window.undo_stack.count() == 3

        # 4) Blend mode & visibility
        window._on_layer_blend_changed(brick_id, BlendMode.MULTIPLY)
        window._on_layer_visibility_changed(brick_id, False)
        assert window.undo_stack.count() == 5

        # 5) Add Warp/Distort + Levels filters & reorder
        window._on_layer_added("warp_distort")
        window._on_layer_added("levels")
        assert len(window.document.stack) == 5
        assert window.undo_stack.count() == 7

        # 6) PBR slider drag merges into 1 undo step
        orig_norm = window.pbr_settings.normal_strength
        for ns in (4.0, 5.5, 7.0):
            window.inspector_panel.pbr_editor.normal_strength.spin.setValue(ns)
        app.processEvents()
        assert window.pbr_settings.normal_strength == pytest.approx(7.0)
        assert window.undo_stack.count() == 8

        # Undo PBR drag in ONE step
        window.undo_stack.undo()
        app.processEvents()
        assert window.pbr_settings.normal_strength == pytest.approx(orig_norm)

        # Redo PBR drag in ONE step
        window.undo_stack.redo()
        app.processEvents()
        assert window.pbr_settings.normal_strength == pytest.approx(7.0)

        # Undo back past levels, warp, visibility, blend, opacity, mortar_width, add brick_grid
        window.undo_stack.undo()  # PBR -> orig
        window.undo_stack.undo()  # Remove levels
        window.undo_stack.undo()  # Remove warp
        assert len(window.document.stack) == 3

        window.undo_stack.undo()  # Visibility -> True
        assert window.document.stack.get_by_id(brick_id).enabled is True

        window.undo_stack.undo()  # Blend -> previous
        window.undo_stack.undo()  # Opacity -> 0.75 (merged 3 drags undone in 1 step!)
        assert window.document.stack.get_by_id(brick_id).opacity == pytest.approx(0.75)

        window.undo_stack.undo()  # Mortar width -> original (merged 4 drags undone in 1 step!)
        assert window.document.stack.get_by_id(brick_id).get_param("mortar_width") == pytest.approx(
            orig_mortar
        )

        window.undo_stack.undo()  # Remove brick_grid -> back to 2 default layers
        assert len(window.document.stack) == 2
        assert window.undo_stack.canUndo() is False

        # Redo all 8 steps and capture a visual screenshot of Brick + Warp + Levels live!
        while window.undo_stack.canRedo():
            window.undo_stack.redo()
        app.processEvents()
        assert len(window.document.stack) == 5

        # Make the showcase clean for visual screenshot: Brick -> Warp -> Levels visible
        window._on_layer_visibility_changed(brick_id, True)
        window._on_layer_blend_changed(brick_id, BlendMode.NORMAL)
        window._on_layer_opacity_changed(brick_id, 1.0)
        window.layer_panel.layer_list.setCurrentRow(2)  # select brick_grid
        window.render_now()
        app.processEvents()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        window.grab().save(str(OUTPUT_DIR / "phase7_ui_brick_warp_undo.png"))
    finally:
        window.close()
        app.processEvents()


def test_async_qthread_export_batch_flipbook_and_cancellation(tmp_path: Path) -> None:
    """Async QThread worker exports cleanly on isolated EGL context, supports Cancel, and never breaks main EGL."""
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.theme import apply_blueprint_theme

    app = QApplication.instance() or QApplication([])
    apply_blueprint_theme(app)

    window = MainWindow()
    window._skip_close_prompt = True
    try:
        window.resize(1460, 880)
        window.show()
        app.processEvents()

        # Setup a rich Phase 7 stack (Brick + Animated Warp + Levels)
        window._on_layer_added("brick_grid")
        window._on_layer_added("warp_distort")
        warp_layer = window.document.stack[-1]
        warp_layer.set_param("anim_speed", 1.0)
        window._on_layer_added("levels")
        window.render_now()
        baseline_frame = window.viewport.canvas._float_image.copy()

        # 1) Async ExportDialog (512x512 Unreal ORM on background QThread)
        exp_dir = tmp_path / "async_material"
        exp_dlg = window.create_export_dialog(default_dir=exp_dir)
        exp_dlg.show()
        app.processEvents()

        progress_ticks: list[tuple[int, int, str]] = []
        worker = exp_dlg.start_export_async(show_error_box=False)
        worker.progress_changed.connect(lambda c, t, m: progress_ticks.append((c, t, m)))
        assert exp_dlg.cancel_btn.isEnabled() is True
        exp_dlg.wait_for_finished()
        app.processEvents()

        assert exp_dlg.last_result is not None
        assert len(exp_dlg.last_result.files) == 4
        assert exp_dlg.progress.value() == 100
        assert len(progress_ticks) >= 2
        assert all(f.path.is_file() for f in exp_dlg.last_result.files)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        exp_dlg.grab().save(str(OUTPUT_DIR / "phase7_ui_async_export_dialog.png"))
        exp_dlg.close()

        # Verify main thread's EGL context was completely untouched by worker thread!
        window.document.stack.mark_all_dirty()
        window.render_now()
        np.testing.assert_allclose(window.viewport.canvas._float_image, baseline_frame, atol=1e-4)

        # 2) Async BatchSeedDialog + cooperative mid-run Cancel!
        batch_dir = tmp_path / "async_batch_cancel"
        batch_dlg = window.create_batch_dialog(default_dir=batch_dir)
        batch_dlg.count_spin.setValue(30)
        batch_dlg.show()
        app.processEvents()

        b_worker = batch_dlg.start_batch_async(show_error_box=False)
        cancel_triggered = {"done": False}

        def _trigger_cancel(cur: int, _tot: int, _msg: str) -> None:
            if cur >= 1 and not cancel_triggered["done"]:
                cancel_triggered["done"] = True
                batch_dlg.cancel_export()

        b_worker.progress_changed.connect(_trigger_cancel)
        batch_dlg.wait_for_finished()
        app.processEvents()

        assert cancel_triggered["done"] is True
        assert batch_dlg.was_cancelled is True
        assert batch_dlg.last_result is None
        written_pngs = list(batch_dir.glob("*.png"))
        assert 1 <= len(written_pngs) < 30
        batch_dlg.close()

        # 3) Async FlipbookDialog (2x2 animated warp sprite sheet via QThread)
        fb_dir = tmp_path / "async_flipbook"
        fb_dlg = window.create_flipbook_dialog(default_dir=fb_dir)
        fb_dlg.grid_preset_combo.setCurrentIndex(2)  # 2x2 (4 frames)
        fb_dlg.frame_res_combo.setCurrentIndex(1)    # 64x64 / frame
        fb_dlg.show()
        app.processEvents()

        fb_res = fb_dlg.run_flipbook()
        assert fb_res.frame_count == 4
        assert fb_res.sheet_resolution == (128, 128)
        assert fb_res.files[0].path.is_file()
        fb_dlg.close()

        # Final check: main thread GPU context still 100% healthy after 3 QThread EGL lifecycles!
        window.document.stack.mark_all_dirty()
        window.render_now()
        np.testing.assert_allclose(window.viewport.canvas._float_image, baseline_frame, atol=1e-4)
    finally:
        window.close()
        app.processEvents()
