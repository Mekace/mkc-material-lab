"""Phase 6 Tests: Flipbook u_time Looping, Custom .OBJ/.GLB 3D Preview & Custom GLSL Shaders.

Note: PySide6 and ui.* imports are intentionally deferred inside UI tests so
Phase 1's strict test_core_is_independent_of_pyside6 check remains valid.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest

from core.custom_glsl import parse_glsl_uniforms
from core.engine import ComputeEngine
from core.layer import Layer, LayerStack
from core.mesh_loader import MeshLoadError, load_glb_mesh, load_mesh_file, load_obj_mesh
from core.pbr import PBRChannel, PBRSettings
from core.presets import BUILTIN_PRESETS
from core.preview3d import PBRPreviewRenderer, Preview3DState, PreviewMesh
from core.project import ProjectDocument, load_project, save_project
from core.schema import BlendMode, ParamType
from exporters.flipbook import FlipbookConfig, FlipbookMode, export_flipbook
from exporters.formats import ExportFormat


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_SHADER = PROJECT_ROOT / "shaders" / "examples" / "custom_plasma_loop.frag"
OUTPUT_DIR = PROJECT_ROOT / "tests" / "output"


def _write_test_obj_torus(
    path: Path,
    *,
    major_r: float = 0.85,
    minor_r: float = 0.34,
    u_seg: int = 32,
    v_seg: int = 18,
) -> Path:
    """Generate a smooth UV-mapped Wavefront .OBJ torus with quad faces."""
    lines = ["# MKC Phase 6 Test Torus (.OBJ)"]
    for i in range(u_seg + 1):
        u = i / float(u_seg)
        theta = u * 2.0 * math.pi
        ct, st = math.cos(theta), math.sin(theta)
        for j in range(v_seg + 1):
            v = j / float(v_seg)
            phi = v * 2.0 * math.pi
            cp, sp = math.cos(phi), math.sin(phi)
            x = (major_r + minor_r * cp) * ct
            y = minor_r * sp
            z = (major_r + minor_r * cp) * st
            nx = cp * ct
            ny = sp
            nz = cp * st
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
            lines.append(f"vt {u * 3.0:.6f} {v:.6f}")
            lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")

    stride = v_seg + 1
    for i in range(u_seg):
        for j in range(v_seg):
            a = i * stride + j + 1
            b = (i + 1) * stride + j + 1
            c = (i + 1) * stride + (j + 1) + 1
            d = i * stride + (j + 1) + 1
            # Emit outward-facing CCW quad faces to verify fan triangulation in load_obj_mesh
            lines.append(f"f {a}/{a}/{a} {d}/{d}/{d} {c}/{c}/{c} {b}/{b}/{b}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_test_glb_cube(path: Path) -> Path:
    """Generate a valid binary glTF 2.0 (.GLB) chamfered box with node TRS transform & UVs."""
    # Build 6 faces (24 vertices, 36 uint16 indices)
    faces = [
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)]),
        ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
        ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]),
        ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
    ]
    uv_quad = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]

    positions = []
    normals = []
    uvs = []
    indices = []
    base = 0
    for norm, corners in faces:
        for corner, uv in zip(corners, uv_quad):
            positions.append(corner)
            normals.append(norm)
            uvs.append(uv)
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4

    pos_arr = np.array(positions, dtype="<f4")
    norm_arr = np.array(normals, dtype="<f4")
    uv_arr = np.array(uvs, dtype="<f4")
    idx_arr = np.array(indices, dtype="<u2")

    pos_bytes = pos_arr.tobytes()
    norm_bytes = norm_arr.tobytes()
    uv_bytes = uv_arr.tobytes()
    idx_bytes = idx_arr.tobytes()

    # Align each bufferView to 4 bytes
    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    off_pos = 0
    off_norm = len(_pad4(pos_bytes))
    off_uv = off_norm + len(_pad4(norm_bytes))
    off_idx = off_uv + len(_pad4(uv_bytes))
    bin_blob = _pad4(pos_bytes) + _pad4(norm_bytes) + _pad4(uv_bytes) + _pad4(idx_bytes)

    gltf = {
        "asset": {"version": "2.0", "generator": "MKC Material Lab Test"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {
                "mesh": 0,
                "translation": [2.0, -1.0, 0.5],
                "rotation": [0.0, 0.3826834, 0.0, 0.9238795],  # 45 deg Y rotation
                "scale": [1.4, 0.9, 1.1],
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "mode": 4,
                    }
                ]
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": off_norm, "byteLength": len(norm_bytes)},
            {"buffer": 0, "byteOffset": off_uv, "byteLength": len(uv_bytes)},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_bytes)},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": [-1.0, -1.0, -1.0],
                "max": [1.0, 1.0, 1.0],
            },
            {"bufferView": 1, "componentType": 5126, "count": len(normals), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uvs), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk1 = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.write_bytes(header + chunk0 + chunk1)
    return path


def test_seamless_u_time_looping_and_static_layer_cache() -> None:
    """Perlin/fBM and Voronoi animate cleanly with u_time, loop at t=0 == t=1, and preserve static cache."""
    stack = LayerStack(resolution=(128, 128))
    static_base = Layer(
        "perlin_fbm",
        name="Static Base",
        seed=11,
        params={"scale": 5.0, "anim_speed": 0.0},
    )
    anim_voronoi = Layer(
        "voronoi",
        name="Animated Voronoi",
        blend_mode=BlendMode.OVERLAY,
        opacity=0.8,
        seed=77,
        params={"scale": 6.0, "anim_speed": 1.0},
    )
    stack.add_layer(static_base)
    stack.add_layer(anim_voronoi)

    with ComputeEngine(resolution=(128, 128)) as engine:
        f0 = engine.render_to_numpy(stack, time=0.0)
        f_mid = engine.render_to_numpy(stack, time=0.5)
        stats_mid = engine.last_stats
        f_end = engine.render_to_numpy(stack, time=1.0)

        # Static layer 0 must stay cached when u_time advances!
        assert stats_mid is not None
        assert stats_mid.skipped_layers == 1
        assert stats_mid.generator_passes == 1

        # Animation must visibly evolve at t=0.5 and loop seamlessly at t=1.0 == t=0.0
        assert float(np.mean(np.abs(f0 - f_mid))) > 0.02
        assert np.allclose(f0, f_end, atol=1e-5)

        # Also verify animated perlin_fbm loops seamlessly (with integer cycles = 2.0)
        p_stack = LayerStack(resolution=(128, 128))
        p_stack.add_layer(
            Layer("perlin_fbm", seed=19, params={"scale": 4.0, "octaves": 4, "anim_speed": 2.0})
        )
        p0 = engine.render_to_numpy(p_stack, time=0.0)
        p_quarter = engine.render_to_numpy(p_stack, time=0.25)
        p1 = engine.render_to_numpy(p_stack, time=1.0)
        assert float(np.mean(np.abs(p0 - p_quarter))) > 0.02
        assert np.allclose(p0, p1, atol=1e-5)


def test_flipbook_sprite_sheet_and_image_sequence_export(tmp_path: Path) -> None:
    """Flipbook exporter writes looping 4x4 Sprite Sheet atlases and numbered Image Sequences."""
    stack = LayerStack(resolution=(64, 64))
    stack.add_layer(
        Layer("perlin_fbm", name="Looping Smoke", seed=33, params={"scale": 5.0, "anim_speed": 1.0})
    )
    pbr = PBRSettings()

    with ComputeEngine(resolution=(64, 64)) as engine:
        # 1) 4x4 Sprite Sheet Atlas
        sheet_dir = tmp_path / "sheet"
        progress_calls: list[tuple[int, int]] = []
        sheet_res = export_flipbook(
            engine,
            stack,
            pbr,
            FlipbookConfig(
                output_dir=sheet_dir,
                base_name="plasma_loop",
                mode=FlipbookMode.SPRITE_SHEET,
                cols=4,
                rows=4,
                frame_resolution=(64, 64),
                export_format=ExportFormat.PNG_8,
                channel=PBRChannel.COMPOSITE,
            ),
            progress_cb=lambda cur, tot, _t: progress_calls.append((cur, tot)),
        )

        assert sheet_res.frame_count == 16
        assert sheet_res.grid == (4, 4)
        assert sheet_res.sheet_resolution == (256, 256)
        assert len(sheet_res.files) == 1
        assert len(progress_calls) == 16
        assert progress_calls[-1] == (16, 16)

        atlas_path = sheet_res.files[0].path
        assert atlas_path.is_file()
        with Image.open(atlas_path) as img:
            assert img.size == (256, 256)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        # Compare frame 0 (row 0, col 0) against frame 8 (row 2, col 0, t=0.5)
        cell0 = arr[0:64, 0:64, :3]
        cell8 = arr[128:192, 0:64, :3]
        assert float(np.mean(np.abs(cell0 - cell8))) > 0.02

        # 2) Image Sequence on derived Normal PBR channel
        seq_dir = tmp_path / "sequence"
        seq_res = export_flipbook(
            engine,
            stack,
            pbr,
            FlipbookConfig(
                output_dir=seq_dir,
                base_name="water_ripples",
                mode=FlipbookMode.IMAGE_SEQUENCE,
                frame_count=8,
                frame_resolution=(64, 64),
                export_format=ExportFormat.PNG_8,
                channel=PBRChannel.NORMAL,
            ),
        )

        assert seq_res.frame_count == 8
        assert len(seq_res.files) == 8
        assert seq_res.files[0].path.name == "water_ripples_normal_000.png"
        assert seq_res.files[7].path.name == "water_ripples_normal_007.png"

        with Image.open(seq_res.files[0].path) as n0_img, Image.open(seq_res.files[4].path) as n4_img:
            n0 = np.asarray(n0_img, dtype=np.float32) / 255.0
            n4 = np.asarray(n4_img, dtype=np.float32) / 255.0
        assert float(np.mean(n0[..., 2])) > 0.65  # Valid tangent-space +Z normal map
        assert float(np.mean(np.abs(n0 - n4))) > 0.01


def test_custom_3d_model_loader_obj_and_glb_rendering(tmp_path: Path) -> None:
    """Custom .OBJ and .GLB models parse cleanly, compute tangents/UVs, and render in PBRPreviewRenderer."""
    obj_path = _write_test_obj_torus(tmp_path / "mkc_torus.obj")
    glb_path = _write_test_glb_cube(tmp_path / "mkc_prism.glb")

    torus = load_obj_mesh(obj_path)
    assert torus.name == "mkc_torus"
    assert torus.has_uvs is True
    assert torus.vertices.shape[1] == 11
    assert torus.triangle_count == 32 * 18 * 2
    assert float(np.linalg.norm(torus.vertices[:, :3], axis=1).max()) <= 1.16
    assert np.all(np.isfinite(torus.vertices))

    prism = load_glb_mesh(glb_path)
    assert prism.name == "mkc_prism"
    assert prism.has_uvs is True
    assert prism.vertices.shape[1] == 11
    assert prism.triangle_count == 12
    assert float(np.linalg.norm(prism.vertices[:, :3], axis=1).max()) <= 1.16
    assert np.all(np.isfinite(prism.vertices))

    # Dispatcher and error handling
    assert load_mesh_file(obj_path).triangle_count == torus.triangle_count
    assert load_mesh_file(glb_path).triangle_count == prism.triangle_count

    bad_path = tmp_path / "invalid.fbx"
    bad_path.write_text("dummy", encoding="utf-8")
    with pytest.raises(MeshLoadError):
        load_mesh_file(bad_path)

    # Render both custom meshes with derived PBR maps
    stack = LayerStack(resolution=(256, 256))
    stack.add_layer(Layer("voronoi", seed=42, params={"scale": 7.0, "mode": 3}))
    pbr = PBRSettings(
        normal_strength=5.5,
        albedo_tint_strength=0.9,
        albedo_color_dark=(0.12, 0.08, 0.06),
        albedo_color_light=(0.88, 0.36, 0.08),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with ComputeEngine(resolution=(256, 256)) as engine:
        maps = engine.derive_pbr(stack, pbr)
        renderer = PBRPreviewRenderer(engine.gl_context, engine.shader_loader, width=384, height=384)
        try:
            assert renderer.has_custom_mesh is False

            renderer.set_custom_mesh(torus)
            assert renderer.has_custom_mesh is True
            assert renderer.custom_mesh_data is torus
            state = Preview3DState(mesh=PreviewMesh.CUSTOM, cam_yaw=28.0, cam_pitch=24.0)
            frame_torus = renderer.render(maps, state)
            assert frame_torus.shape == (384, 384, 4)
            assert frame_torus.dtype == np.uint8
            Image.fromarray(frame_torus, mode="RGBA").save(
                OUTPUT_DIR / "phase6_custom_mesh_torus.png"
            )

            renderer.set_custom_mesh(prism)
            frame_prism = renderer.render(maps, state)
            assert frame_prism.shape == (384, 384, 4)
            Image.fromarray(frame_prism, mode="RGBA").save(
                OUTPUT_DIR / "phase6_custom_mesh_glb.png"
            )

            # Different silhouettes/UVs must produce substantially different 3D frames
            assert float(np.mean(np.abs(frame_torus.astype(np.float32) - frame_prism.astype(np.float32)))) > 8.0
        finally:
            renderer.release()


def test_custom_glsl_shader_uniform_discovery_render_filter_and_error_recovery(
    tmp_path: Path,
) -> None:
    """Custom .frag shaders auto-discover uniforms, persist in JSON, bind u_input, and log compile errors safely."""
    assert EXAMPLE_SHADER.is_file()
    specs, uses_input = parse_glsl_uniforms(EXAMPLE_SHADER.read_text(encoding="utf-8"))
    assert uses_input is False
    by_name = {s.name: s for s in specs}

    # Built-in uniforms must be excluded; custom uniforms must have parsed metadata
    for builtin in ("u_resolution", "u_time", "u_seed", "u_input"):
        assert builtin not in by_name
    assert set(by_name.keys()) == {
        "u_rings",
        "u_twist",
        "u_pulse",
        "u_accent_color",
        "u_base_color",
        "u_invert",
    }
    assert by_name["u_rings"].param_type == ParamType.FLOAT
    assert by_name["u_rings"].default == pytest.approx(6.0)
    assert by_name["u_rings"].min_value == pytest.approx(1.0)
    assert by_name["u_rings"].max_value == pytest.approx(24.0)
    assert by_name["u_accent_color"].param_type == ParamType.COLOR
    assert by_name["u_invert"].param_type == ParamType.BOOL

    # 1) Compile, render, loop u_time, mutate custom uniforms, and round-trip JSON
    stack = LayerStack(resolution=(128, 128))
    glsl_layer = Layer("custom_glsl", name="Plasma Loop", params={"shader_path": str(EXAMPLE_SHADER)})
    stack.add_layer(glsl_layer)

    with ComputeEngine(resolution=(128, 128)) as engine:
        f0 = engine.render_to_numpy(stack, time=0.0)
        status = engine.get_custom_shader_status(glsl_layer.id)
        assert status is not None and status.ok is True
        assert len(status.uniform_specs) == 6

        f_mid = engine.render_to_numpy(stack, time=0.5)
        f1 = engine.render_to_numpy(stack, time=1.0)
        assert float(np.mean(np.abs(f0 - f_mid))) > 0.03
        assert np.allclose(f0, f1, atol=1e-5)

        # Mutate dynamic uniforms -> verify pixels change and JSON persists them
        glsl_layer.set_custom_uniform("u_rings", 16.0)
        glsl_layer.set_custom_uniform("u_invert", True)
        f_mut = engine.render_to_numpy(stack, time=0.0)
        assert float(np.mean(np.abs(f0 - f_mut))) > 0.10

        proj_file = tmp_path / "custom_glsl_project.json"
        save_project(ProjectDocument(name="CustomGLSLTest", stack=stack), proj_file)
        loaded_doc = load_project(proj_file)
        loaded_layer = loaded_doc.stack.layers[0]
        assert loaded_layer.get_custom_uniform("u_rings") == pytest.approx(16.0)
        assert loaded_layer.get_custom_uniform("u_invert") is True
        f_reloaded = engine.render_to_numpy(loaded_doc.stack, time=0.0)
        assert np.allclose(f_mut, f_reloaded, atol=1e-5)

        # 2) Filter-style custom shader declaring `uniform sampler2D u_input;`
        filter_frag = tmp_path / "custom_invert_filter.frag"
        filter_frag.write_text(
            """#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_input;
uniform float u_strength; // min=0.0 max=1.0 default=1.0 step=0.05
void main() {
    vec4 src = texture(u_input, v_uv);
    vec3 inv = 1.0 - src.rgb;
    frag_color = vec4(mix(src.rgb, inv, u_strength), src.a);
}
""",
            encoding="utf-8",
        )
        f_stack = LayerStack(resolution=(128, 128))
        f_stack.add_layer(Layer("voronoi", seed=5, params={"scale": 5.0}))
        base_only = engine.render_to_numpy(f_stack)

        flt_layer = Layer("custom_glsl", name="Invert Filter", params={"shader_path": str(filter_frag)})
        f_stack.add_layer(flt_layer)
        inverted = engine.render_to_numpy(f_stack)
        flt_status = engine.get_custom_shader_status(flt_layer.id)
        assert flt_status is not None and flt_status.ok is True
        assert flt_status.uses_input_texture is True
        assert np.allclose(inverted[..., :3], 1.0 - base_only[..., :3], atol=1e-4)

        # 3) Live error log & recovery on disk edit
        broken_frag = tmp_path / "live_edit.frag"
        broken_frag.write_text(
            "#version 330 core\nin vec2 v_uv;\nout vec4 frag_color;\nvoid main() { frag_color = UNDEFINED_SYMBOL; }\n",
            encoding="utf-8",
        )
        err_stack = LayerStack(resolution=(64, 64))
        err_layer = Layer("custom_glsl", name="Broken Shader", params={"shader_path": str(broken_frag)})
        err_stack.add_layer(err_layer)

        # Must NOT raise; renders fallback and records non-empty GLSL error log
        fallback_img = engine.render_to_numpy(err_stack)
        assert fallback_img.shape == (64, 64, 4)
        err_status = engine.get_custom_shader_status(err_layer.id)
        assert err_status is not None and err_status.ok is False
        assert "UNDEFINED_SYMBOL" in err_status.log or "Hatası" in err_status.log

        # Fix shader on disk and live-reload
        broken_frag.write_text(
            "#version 330 core\nin vec2 v_uv;\nout vec4 frag_color;\nvoid main() { frag_color = vec4(0.9, 0.35, 0.05, 1.0); }\n",
            encoding="utf-8",
        )
        fixed_status = engine.reload_custom_shader(err_layer)
        assert fixed_status.ok is True
        fixed_img = engine.render_to_numpy(err_stack)
        assert float(np.mean(fixed_img[..., 0])) == pytest.approx(0.9, abs=1e-2)
        assert float(np.mean(fixed_img[..., 1])) == pytest.approx(0.35, abs=1e-2)


def test_phase6_ui_animation_flipbook_custom_mesh_and_custom_glsl_screenshots(
    tmp_path: Path,
) -> None:
    """Verify Phase 6 UI: Custom GLSL dynamic sliders + live compile log, .OBJ/.GLB 3D view & Flipbook Dialog."""
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.theme import apply_blueprint_theme
    from ui.viewport import ViewportMode

    app = QApplication.instance() or QApplication([])
    apply_blueprint_theme(app)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    obj_path = _write_test_obj_torus(tmp_path / "mkc_torus.obj")
    glb_path = _write_test_glb_cube(tmp_path / "mkc_prism.glb")

    window = MainWindow()
    window._skip_close_prompt = True
    try:
        window.resize(1460, 880)
        window.show()
        app.processEvents()

        # A) Drag-and-drop Custom GLSL .frag shader -> auto-generated sliders + live animation playback
        assert window.handle_dropped_file(EXAMPLE_SHADER) is True
        app.processEvents()

        active_layer = window._current_layer()
        assert active_layer is not None and active_layer.layer_type == "custom_glsl"
        assert window.inspector_panel.get_param_widget("u_rings") is not None
        assert window.inspector_panel.get_param_widget("u_twist") is not None
        assert window.inspector_panel.get_param_widget("u_accent_color") is not None
        assert window.inspector_panel.get_param_widget("u_invert") is not None
        assert hasattr(window.inspector_panel, "glsl_log_box")
        assert "Derleme başarılı" in window.inspector_panel.glsl_log_box.toPlainText()

        # Scrub timeline + tick playback loop
        window.viewport.time_slider.setValue(250)
        app.processEvents()
        prev_t = window._anim_time
        window._on_anim_tick()
        app.processEvents()
        assert window._anim_time != prev_t
        window.grab().save(str(OUTPUT_DIR / "phase6_ui_custom_glsl.png"))

        # Open Flipbook Dialog on animated custom shader, capture screenshot, and execute export
        fb_dialog = window.create_flipbook_dialog(default_dir=tmp_path / "flipbook_ui")
        fb_dialog.frame_res_combo.setCurrentIndex(1)  # 64 x 64 / kare
        fb_dialog.show()
        app.processEvents()
        fb_dialog.grab().save(str(OUTPUT_DIR / "phase6_ui_flipbook_dialog.png"))
        fb_result = fb_dialog.run_flipbook()
        assert fb_result.frame_count == 16
        assert fb_result.sheet_resolution == (256, 256)
        assert fb_result.files[0].path.is_file()
        fb_dialog.close()

        # Verify broken custom GLSL shader displays live error log without crashing
        bad_frag = tmp_path / "broken_ui.frag"
        bad_frag.write_text(
            "#version 330 core\nin vec2 v_uv;\nout vec4 frag_color;\nvoid main() { frag_color = bad_var; }\n",
            encoding="utf-8",
        )
        assert window.handle_dropped_file(bad_frag) is True
        app.processEvents()
        assert "Hatası" in window.inspector_panel.glsl_log_box.toPlainText()

        # B) Load a rich built-in material preset and drop custom .OBJ torus into 3D PBR Viewport
        rust_preset = next(p for p in BUILTIN_PRESETS if "metal" in p.preset_id or "pas" in p.name.lower())
        window.apply_preset(rust_preset)
        app.processEvents()

        assert window.handle_dropped_file(obj_path) is True
        app.processEvents()
        assert window.viewport.mode == ViewportMode.PBR_3D
        assert window.viewport.viewport3d.state.mesh == PreviewMesh.CUSTOM
        assert window.viewport.viewport3d.custom_btn.isEnabled() is True
        window.viewport.viewport3d.state.cam_yaw = 26.0
        window.viewport.viewport3d.state.cam_pitch = 28.0
        window.render_now()
        app.processEvents()
        window.grab().save(str(OUTPUT_DIR / "phase6_ui_custom_3d_model.png"))

        # Also verify .GLB custom mesh loads cleanly through MainWindow
        glb_mesh = window.load_custom_mesh(glb_path)
        assert glb_mesh.triangle_count == 12
        assert window.viewport.viewport3d.state.mesh == PreviewMesh.CUSTOM
    finally:
        window.close()
        app.processEvents()
