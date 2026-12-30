"""Phase 2 tests for JSON project persistence and PySide6 live Blueprint UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from core.engine import ComputeEngine
from core.layer import Layer, LayerStack
from core.project import (
    APP_ID,
    APP_TITLE,
    ProjectDocument,
    ProjectFileError,
    create_default_project,
    load_project,
    save_project,
)
from core.schema import LAYER_REGISTRY, BlendMode


OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def test_core_project_is_independent_of_pyside6() -> None:
    """core.project must remain completely decoupled from PySide6."""
    assert not any(mod.startswith("PySide6") for mod in sys.modules)


def test_json_project_roundtrip_and_non_destructive_storage(tmp_path: Path) -> None:
    """JSON project saves strictly parameters/order/seeds/resolution and reproduces exact GPU output."""
    stack = LayerStack(resolution=(256, 256))
    stack.add_layer(
        Layer(
            "perlin_fbm",
            name="Base FBM",
            seed=123,
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
            params={"scale": 6.0, "octaves": 6, "persistence": 0.55, "ridge": True},
        )
    )
    stack.add_layer(
        Layer(
            "voronoi",
            name="Crack Mask",
            seed=456,
            enabled=True,
            blend_mode=BlendMode.HEIGHT_BLEND,
            opacity=0.82,
            height_contrast=0.18,
            params={"scale": 9.0, "jitter": 0.75, "mode": 3, "metric": 0},
        )
    )
    doc = ProjectDocument(name="Basalt Cliff", stack=stack, metadata={"author": "MKC"})

    with ComputeEngine(resolution=(256, 256)) as eng:
        before_pixels = eng.render_to_numpy(doc.stack)

    project_path = save_project(doc, tmp_path / "basalt_cliff")
    assert project_path.suffix == ".json"
    assert project_path.is_file()
    # Non-destructive JSON must be tiny (no pixel data)
    assert project_path.stat().st_size < 4096

    raw = json.loads(project_path.read_text(encoding="utf-8"))
    assert raw["app"] == APP_ID
    assert raw["resolution"] == [256, 256]
    assert len(raw["layers"]) == 2
    assert "pixels" not in raw

    reloaded = load_project(project_path)
    assert reloaded.name == "Basalt Cliff"
    assert reloaded.stack.resolution == (256, 256)
    assert len(reloaded.stack) == 2
    assert reloaded.stack[0].seed == 123
    assert reloaded.stack[0].get_param("ridge") is True
    assert reloaded.stack[1].blend_mode == BlendMode.HEIGHT_BLEND
    assert reloaded.stack[1].opacity == pytest.approx(0.82)
    assert reloaded.stack[1].height_contrast == pytest.approx(0.18)

    with ComputeEngine(resolution=(256, 256)) as eng:
        after_pixels = eng.render_to_numpy(reloaded.stack)

    np.testing.assert_allclose(before_pixels, after_pixels, atol=1e-6)


def test_json_project_validation_errors(tmp_path: Path) -> None:
    """Invalid or corrupt project files must fail with clear ProjectFileError."""
    with pytest.raises(ProjectFileError):
        load_project(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ProjectFileError):
        load_project(bad_json)

    wrong_app = tmp_path / "wrong_app.json"
    wrong_app.write_text(json.dumps({"app": "other-tool", "resolution": [64, 64], "layers": []}))
    with pytest.raises(ProjectFileError):
        load_project(wrong_app)

    future_ver = tmp_path / "future.json"
    future_ver.write_text(
        json.dumps({"app": APP_ID, "schema_version": 99, "resolution": [64, 64], "layers": []})
    )
    with pytest.raises(ProjectFileError):
        load_project(future_ver)

    bad_layer = tmp_path / "bad_layer.json"
    bad_layer.write_text(
        json.dumps(
            {
                "app": APP_ID,
                "schema_version": 1,
                "resolution": [128, 128],
                "layers": [{"layer_type": "unknown_shader"}],
            }
        )
    )
    with pytest.raises(ProjectFileError):
        load_project(bad_layer)


def test_main_window_live_inspector_layers_viewport_and_screenshots(tmp_path: Path) -> None:
    """End-to-end test of Blueprint UI, dynamic inspector, live sliders, tiling, and JSON/PNG I/O."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication

    from ui.inspector_panel import _FloatParamControl, _IntParamControl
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
        assert APP_TITLE in window.windowTitle()
        assert len(window.document.stack) == 2
        assert window.viewport.canvas._pixmap is not None
        assert window.viewport.canvas._pixmap.width() == 512
        assert window.viewport.canvas._pixmap.height() == 512

        # 1. Verify Dynamic Inspector auto-built all Voronoi schema params for selected top layer
        top_layer = window.document.stack[-1]
        assert top_layer.layer_type == "voronoi"
        for spec in LAYER_REGISTRY["voronoi"].params:
            assert window.inspector_panel.get_param_widget(spec.name) is not None

        # 2. Live slider drag updates GPU output automatically on the next event tick
        before = window.viewport.canvas._float_image.copy()
        scale_widget = window.inspector_panel.get_param_widget("scale")
        assert isinstance(scale_widget, _FloatParamControl)
        scale_widget.spin.setValue(12.0)
        qapp.processEvents()
        after_scale = window.viewport.canvas._float_image.copy()
        assert float(np.mean(np.abs(before - after_scale))) > 0.02
        assert window.engine.last_stats is not None
        assert window.engine.last_stats.generator_passes == 1
        assert window.engine.last_stats.skipped_layers == 1  # Base Perlin skipped via cache!

        # 3. Opacity slider change uses cached generator output (0 generator passes!)
        window.layer_panel.opacity_slider.setValue(50)
        qapp.processEvents()
        assert window.engine.last_stats is not None
        assert window.engine.last_stats.generator_passes == 0
        assert window.engine.last_stats.blend_passes == 1
        assert top_layer.opacity == pytest.approx(0.5)

        # 4. Select base Perlin layer -> Inspector dynamically rebuilds Perlin params
        base_layer = window.document.stack[0]
        window.layer_panel.layer_list.setCurrentRow(1)  # visual row 1 == bottom stack[0]
        qapp.processEvents()
        for spec in LAYER_REGISTRY["perlin_fbm"].params:
            assert window.inspector_panel.get_param_widget(spec.name) is not None
        oct_widget = window.inspector_panel.get_param_widget("octaves")
        assert isinstance(oct_widget, _IntParamControl)
        oct_widget.spin.setValue(7)
        qapp.processEvents()
        window.render_now()
        assert base_layer.get_param("octaves") == 7

        # 5. Add a 3rd layer, reorder, toggle visibility, duplicate, remove
        window._on_layer_added("perlin_fbm")
        qapp.processEvents()
        window.render_now()
        assert len(window.document.stack) == 3

        added_id = window.document.stack[-1].id
        window._on_layer_visibility_changed(added_id, False)
        qapp.processEvents()
        window.render_now()
        assert window.document.stack[-1].enabled is False

        window._on_layer_visibility_changed(added_id, True)
        window._on_layer_move_requested(added_id, -1)  # Move down by 1 in stack
        qapp.processEvents()
        window.render_now()
        assert window.document.stack[1].id == added_id

        # 6. Drag-drop order signal test (move middle back to top)
        ids = [l.id for l in window.document.stack.layers]
        reordered = [ids[0], ids[2], ids[1]]
        window._selected_layer_id = added_id
        window._on_layer_order_changed(reordered)
        qapp.processEvents()
        window.render_now()
        assert [l.id for l in window.document.stack.layers] == reordered

        # 7. Save project JSON via MainWindow, modify stack, then reload and verify exact match
        saved_pixels = window.viewport.canvas._float_image.copy()
        proj_file = window.save_project_to_path(tmp_path / "ui_test_project.json")
        assert proj_file.is_file()
        assert window._modified is False

        window._on_layer_removed(added_id)
        qapp.processEvents()
        window.render_now()
        assert len(window.document.stack) == 2

        window.load_project_from_path(proj_file)
        qapp.processEvents()
        assert len(window.document.stack) == 3
        np.testing.assert_allclose(window.viewport.canvas._float_image, saved_pixels, atol=1e-5)

        # 8. Export PNG via MainWindow
        png_path = window.export_png_to_path(tmp_path / "ui_export.png")
        assert png_path.is_file()
        with Image.open(png_path) as img:
            assert img.size == (512, 512)
            assert img.mode == "RGBA"

        # 9. Test 2D Single and 2D 3x3 Tiling mode switching + capture UI screenshots
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        window.action_new_project()
        window.viewport.set_mode(ViewportMode.SINGLE_2D)
        window.viewport.fit_to_view()
        qapp.processEvents()
        window.grab().save(str(OUTPUT_DIR / "phase2_ui_2d_single.png"))

        window.viewport.set_mode(ViewportMode.TILING_3X3)
        window.viewport.seam_btn.setChecked(True)
        window.viewport.fit_to_view()
        qapp.processEvents()
        assert window.viewport.mode == ViewportMode.TILING_3X3
        assert window.viewport.canvas.show_seam_guides is True
        window.grab().save(str(OUTPUT_DIR / "phase2_ui_3x3_tiling.png"))

        assert (OUTPUT_DIR / "phase2_ui_2d_single.png").stat().st_size > 15_000
        assert (OUTPUT_DIR / "phase2_ui_3x3_tiling.png").stat().st_size > 15_000
    finally:
        window.close()
        qapp.processEvents()
