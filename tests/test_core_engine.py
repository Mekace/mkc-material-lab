"""Phase 1 unit tests for MKC's Material Lab GPU Compute Engine.

Verifies:
- Complete UI independence (no PySide6 imports in core)
- ModernGL offscreen context and RGBA32F (32-bit float) precision
- Seamless Perlin/fBM and Voronoi GLSL generators
- All 6 Blend modes against NumPy ground-truth math
- Ping-Pong FBO & Dirty Flag partial recomputation telemetry and exactness
- End-to-end PNG image generation
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core import BlendMode, ComputeEngine, Layer, LayerStack


OUTPUT_DIR = Path(__file__).resolve().parent / "output"


@pytest.fixture(scope="module")
def engine() -> ComputeEngine:
    eng = ComputeEngine(resolution=(256, 256))
    yield eng
    eng.release()


def _fresh_reference(stack: LayerStack) -> np.ndarray:
    """Render an identical stack from scratch on an uncached engine for ground-truth comparison."""
    cloned = LayerStack.from_dict(stack.to_dict())
    with ComputeEngine(resolution=cloned.resolution, enable_checkpoints=False) as ref_engine:
        return ref_engine.render_to_numpy(cloned)


def test_core_is_independent_of_pyside6() -> None:
    """The core compute engine must not pull in PySide6."""
    assert not any(mod.startswith("PySide6") for mod in sys.modules)


def test_rgba32f_precision_and_no_8bit_banding(engine: ComputeEngine) -> None:
    """Intermediate FBOs must be RGBA32F and preserve >256 tonal levels and >1.0 HDR values."""
    stack = LayerStack(resolution=(256, 256))
    stack.add_layer(Layer("perlin_fbm", seed=101, params={"scale": 4.0, "octaves": 4}))

    target = engine.evaluate(stack)
    assert target.dtype == "f4"
    assert target.components == 4

    arr = target.read_numpy()
    assert arr.dtype == np.float32
    assert arr.shape == (256, 256, 4)

    # 8-bit buffers can represent at most 256 distinct channel values; float32 has thousands
    unique_levels = np.unique(arr[..., 0]).size
    assert unique_levels > 5000, f"Expected >5000 float32 levels, got {unique_levels}"

    # Verify Add blend retains >1.0 HDR headroom inside RGBA32F without premature clipping
    stack.add_layer(
        Layer(
            "perlin_fbm",
            seed=202,
            blend_mode=BlendMode.ADD,
            opacity=1.0,
            params={"scale": 4.0, "octaves": 3, "brightness": 0.25},
        )
    )
    added = engine.render_to_numpy(stack)
    assert float(added[..., 0].max()) > 1.2, "Expected unclamped HDR values > 1.2 in RGBA32F"


def test_perlin_fbm_determinism_and_seamlessness(engine: ComputeEngine) -> None:
    """Perlin/fBM should be deterministic per seed, sensitive to seed, and seamless across edges."""
    stack_a = LayerStack(resolution=(256, 256))
    layer_a = Layer("perlin_fbm", seed=77, params={"scale": 6.0, "octaves": 5, "seamless": True})
    stack_a.add_layer(layer_a)
    img_a1 = engine.render_to_numpy(stack_a)

    # Same seed on fresh stack -> identical
    stack_b = LayerStack(resolution=(256, 256))
    stack_b.add_layer(Layer("perlin_fbm", seed=77, params={"scale": 6.0, "octaves": 5, "seamless": True}))
    img_a2 = engine.render_to_numpy(stack_b)
    np.testing.assert_allclose(img_a1, img_a2, atol=1e-6)

    # Different seed -> different pattern
    layer_a.set_seed(88)
    img_diff = engine.render_to_numpy(stack_a)
    assert float(np.mean(np.abs(img_a1[..., 0] - img_diff[..., 0]))) > 0.05

    # Seamlessness check: opposite borders should have similar delta as adjacent interior pixels
    ch = img_a1[..., 0]
    interior_dx = float(np.mean(np.abs(ch[:, 1:] - ch[:, :-1])))
    seam_dx = float(np.mean(np.abs(ch[:, 0] - ch[:, -1])))
    interior_dy = float(np.mean(np.abs(ch[1:, :] - ch[:-1, :])))
    seam_dy = float(np.mean(np.abs(ch[0, :] - ch[-1, :])))

    assert seam_dx < interior_dx * 2.0 + 1e-3, f"Horizontal seam detected: {seam_dx} vs {interior_dx}"
    assert seam_dy < interior_dy * 2.0 + 1e-3, f"Vertical seam detected: {seam_dy} vs {interior_dy}"

    # Strict toroidal shift invariance (including negative UV offsets)
    s_shift = LayerStack(resolution=(256, 256))
    s_shift.add_layer(
        Layer(
            "perlin_fbm",
            seed=77,
            params={"scale": 6.0, "octaves": 5, "seamless": True, "offset_x": -0.5, "offset_y": -0.25},
        )
    )
    shifted = engine.render_to_numpy(s_shift)[..., 0]
    # Note: flip_y flips vertical direction, so offset_y=-0.25 shifts rows by -64 in top-down array
    expected = np.roll(np.roll(ch, 128, axis=1), -64, axis=0)
    np.testing.assert_allclose(shifted, expected, atol=1e-4)


@pytest.mark.parametrize("mode", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("metric", [0, 1, 2])
def test_voronoi_modes_metrics_and_seamlessness(
    engine: ComputeEngine,
    mode: int,
    metric: int,
) -> None:
    """All Voronoi output modes and distance metrics must render valid seamless patterns."""
    stack = LayerStack(resolution=(128, 128))
    stack.add_layer(
        Layer(
            "voronoi",
            seed=1337,
            params={"scale": 6.0, "jitter": 0.9, "mode": mode, "metric": metric, "seamless": True},
        )
    )
    arr = engine.render_to_numpy(stack)
    ch = arr[..., 0]

    assert np.isfinite(ch).all()
    assert float(ch.min()) >= 0.0
    assert float(ch.max()) <= 1.0
    assert float(ch.std()) > 0.05, f"Voronoi mode={mode}, metric={metric} looks flat"

    # For continuous distance modes (0..3), verify seamlessness across boundaries
    if mode != 4:
        interior_dx = float(np.mean(np.abs(ch[:, 1:] - ch[:, :-1])))
        seam_dx = float(np.mean(np.abs(ch[:, 0] - ch[:, -1])))
        interior_dy = float(np.mean(np.abs(ch[1:, :] - ch[:-1, :])))
        seam_dy = float(np.mean(np.abs(ch[0, :] - ch[-1, :])))
        assert seam_dx < interior_dx * 2.5 + 1e-3
        assert seam_dy < interior_dy * 2.5 + 1e-3

    # Strict toroidal shift invariance on continuous Euclidean modes (including negative offsets)
    if metric == 0 and mode in (0, 2, 3):
        s_shift = LayerStack(resolution=(128, 128))
        s_shift.add_layer(
            Layer(
                "voronoi",
                seed=1337,
                params={
                    "scale": 6.0,
                    "jitter": 0.9,
                    "mode": mode,
                    "metric": metric,
                    "seamless": True,
                    "offset_x": -0.5,
                    "offset_y": 0.25,
                },
            )
        )
        shifted = engine.render_to_numpy(s_shift)[..., 0]
        expected = np.roll(np.roll(ch, 64, axis=1), 32, axis=0)
        np.testing.assert_allclose(shifted, expected, atol=1e-4)


@pytest.mark.parametrize(
    "blend_mode",
    [
        BlendMode.NORMAL,
        BlendMode.MULTIPLY,
        BlendMode.ADD,
        BlendMode.SCREEN,
        BlendMode.OVERLAY,
        BlendMode.HEIGHT_BLEND,
    ],
)
def test_blend_modes_match_reference_math(
    engine: ComputeEngine,
    blend_mode: BlendMode,
) -> None:
    """Every GLSL blend mode must match exact analytical float32 math."""
    opacity = 0.72
    height_contrast = 0.12

    base_stack = LayerStack(resolution=(128, 128))
    base_stack.add_layer(Layer("perlin_fbm", seed=11, params={"scale": 5.0, "octaves": 4}))
    base = engine.render_to_numpy(base_stack)[..., :3]

    top_stack = LayerStack(resolution=(128, 128))
    top_stack.add_layer(Layer("voronoi", seed=22, params={"scale": 6.0, "mode": 3}))
    top = engine.render_to_numpy(top_stack)[..., :3]

    combined = LayerStack(resolution=(128, 128))
    combined.add_layer(Layer("perlin_fbm", seed=11, params={"scale": 5.0, "octaves": 4}))
    combined.add_layer(
        Layer(
            "voronoi",
            seed=22,
            blend_mode=blend_mode,
            opacity=opacity,
            height_contrast=height_contrast,
            params={"scale": 6.0, "mode": 3},
        )
    )
    gpu_rgb = engine.render_to_numpy(combined)[..., :3]

    if blend_mode == BlendMode.NORMAL:
        blended = top
    elif blend_mode == BlendMode.MULTIPLY:
        blended = base * top
    elif blend_mode == BlendMode.ADD:
        blended = base + top
    elif blend_mode == BlendMode.SCREEN:
        blended = 1.0 - (1.0 - base) * (1.0 - top)
    elif blend_mode == BlendMode.OVERLAY:
        blended = np.where(base < 0.5, 2.0 * base * top, 1.0 - 2.0 * (1.0 - base) * (1.0 - top))
    elif blend_mode == BlendMode.HEIGHT_BLEND:
        w_lum = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        h_base = np.tensordot(base, w_lum, axes=([-1], [0]))[..., None]
        h_top = np.tensordot(top, w_lum, axes=([-1], [0]))[..., None]
        ma = np.maximum(h_base, h_top) - height_contrast
        w1 = np.maximum(h_base - ma, 0.0)
        w2 = np.maximum(h_top - ma, 0.0)
        blended = (base * w1 + top * w2) / np.maximum(w1 + w2, 1e-6)
    else:
        raise AssertionError(f"Unhandled blend mode: {blend_mode}")

    expected = base * (1.0 - opacity) + blended * opacity
    np.testing.assert_allclose(gpu_rgb, expected, atol=1e-4)


def test_dirty_flag_and_ping_pong_caching() -> None:
    """Editing layer k must recompute only layers k..N-1 while matching an uncached reference."""
    stack = LayerStack(resolution=(128, 128))
    l0 = Layer("perlin_fbm", name="Base Terrain", seed=10, params={"scale": 4.0, "octaves": 5})
    l1 = Layer(
        "voronoi",
        name="Rock Cells",
        seed=20,
        blend_mode=BlendMode.HEIGHT_BLEND,
        opacity=0.85,
        height_contrast=0.15,
        params={"scale": 6.0, "mode": 3},
    )
    l2 = Layer(
        "perlin_fbm",
        name="Fine Grit",
        seed=30,
        blend_mode=BlendMode.OVERLAY,
        opacity=0.35,
        params={"scale": 16.0, "octaves": 4, "ridge": True},
    )
    stack.add_layer(l0)
    stack.add_layer(l1)
    stack.add_layer(l2)

    with ComputeEngine(resolution=(128, 128), enable_checkpoints=True) as eng:
        # 1. Cold evaluation: all 3 layers generate & blend
        out0 = eng.render_to_numpy(stack)
        stats0 = eng.last_stats
        assert stats0 is not None
        assert stats0.generator_passes == 3
        assert stats0.blend_passes == 3
        assert stats0.skipped_layers == 0
        assert not stats0.cache_hit_full
        np.testing.assert_allclose(out0, _fresh_reference(stack), atol=1e-5)

        # 2. Immediate re-evaluation with no edits: full cache hit (0 GPU passes)
        out1 = eng.render_to_numpy(stack)
        stats1 = eng.last_stats
        assert stats1 is not None
        assert stats1.cache_hit_full is True
        assert stats1.generator_passes == 0
        assert stats1.blend_passes == 0
        assert stats1.skipped_layers == 3
        np.testing.assert_array_equal(out0, out1)

        # 3. Edit top layer (L2) generator param: skip L0 & L1 completely
        l2.set_param("scale", 24.0)
        out2 = eng.render_to_numpy(stack)
        stats2 = eng.last_stats
        assert stats2 is not None
        assert stats2.first_dirty_index == 2
        assert stats2.generator_passes == 1
        assert stats2.blend_passes == 1
        assert stats2.skipped_layers == 2
        np.testing.assert_allclose(out2, _fresh_reference(stack), atol=1e-5)

        # 4. Edit middle layer (L1) opacity only: 0 generator passes, 2 blend passes (L1 & L2)
        l1.set_opacity(0.5)
        out3 = eng.render_to_numpy(stack)
        stats3 = eng.last_stats
        assert stats3 is not None
        assert stats3.first_dirty_index == 1
        assert stats3.generator_passes == 0
        assert stats3.blend_passes == 2
        assert stats3.skipped_layers == 1
        np.testing.assert_allclose(out3, _fresh_reference(stack), atol=1e-5)

        # 5. Edit middle layer (L1) generator param: 1 generator pass (L1 only; L2 source reused!), 2 blend passes
        l1.set_param("jitter", 0.45)
        out4 = eng.render_to_numpy(stack)
        stats4 = eng.last_stats
        assert stats4 is not None
        assert stats4.first_dirty_index == 1
        assert stats4.generator_passes == 1
        assert stats4.blend_passes == 2
        assert stats4.skipped_layers == 1
        np.testing.assert_allclose(out4, _fresh_reference(stack), atol=1e-5)

        # 6. Disable L1, mutate L1 while disabled -> no spurious dirty, then re-enable L1
        l1.set_enabled(False)
        out_disabled = eng.render_to_numpy(stack)
        assert eng.last_stats is not None
        assert eng.last_stats.generator_passes == 0
        assert eng.last_stats.blend_passes == 1  # Only L2 recomposites over L0
        np.testing.assert_allclose(out_disabled, _fresh_reference(stack), atol=1e-5)

        l1.set_param("scale", 9.0)
        _ = eng.render_to_numpy(stack)
        assert eng.last_stats is not None
        assert eng.last_stats.cache_hit_full is True  # Editing hidden layer triggers 0 GPU passes

        l1.set_enabled(True)
        out_reenabled = eng.render_to_numpy(stack)
        assert eng.last_stats is not None
        assert eng.last_stats.generator_passes == 1  # L1 regenerates with new scale=9.0
        assert eng.last_stats.blend_passes == 2
        np.testing.assert_allclose(out_reenabled, _fresh_reference(stack), atol=1e-5)

        # 7. Reorder layers (move L2 to index 1): 0 generator passes (all sources cached!), 2 blend passes
        stack.move_layer(2, 1)
        out_moved = eng.render_to_numpy(stack)
        assert eng.last_stats is not None
        assert eng.last_stats.generator_passes == 0
        assert eng.last_stats.blend_passes == 2
        assert eng.last_stats.skipped_layers == 1
        np.testing.assert_allclose(out_moved, _fresh_reference(stack), atol=1e-5)

        # 8. Remove tail layer: instant checkpoint reuse (0 shader passes)
        stack.remove_layer(2)
        out_popped = eng.render_to_numpy(stack)
        assert eng.last_stats is not None
        assert eng.last_stats.generator_passes == 0
        assert eng.last_stats.blend_passes == 0
        np.testing.assert_allclose(out_popped, _fresh_reference(stack), atol=1e-5)

        # 9. Resolution change forces clean resize and full regeneration
        stack.set_resolution(256, 256)
        out_resized = eng.render_to_numpy(stack)
        assert out_resized.shape == (256, 256, 4)
        assert eng.last_stats is not None
        assert eng.last_stats.generator_passes == 2
        assert eng.last_stats.blend_passes == 2
        np.testing.assert_allclose(out_resized, _fresh_reference(stack), atol=1e-5)


def test_generate_phase1_png_outputs() -> None:
    """Generate and validate real 512x512 PNG textures via the GPU Compute Engine."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with ComputeEngine(resolution=(512, 512)) as eng:
        # 1. Perlin / fBM standalone
        s_perlin = LayerStack(resolution=(512, 512))
        s_perlin.add_layer(
            Layer("perlin_fbm", seed=42, params={"scale": 6.0, "octaves": 6, "persistence": 0.55})
        )
        p_perlin = eng.save_png(s_perlin, OUTPUT_DIR / "phase1_perlin_fbm.png")

        # 2. Voronoi Edge Distance standalone (crisp stone cracks)
        s_voronoi = LayerStack(resolution=(512, 512))
        s_voronoi.add_layer(
            Layer(
                "voronoi",
                seed=77,
                params={"scale": 8.0, "jitter": 0.9, "mode": 3, "contrast": 1.15},
            )
        )
        p_voronoi = eng.save_png(s_voronoi, OUTPUT_DIR / "phase1_voronoi_edges.png")

        # 3. Multi-layer composite (Perlin + Voronoi Height Blend + Ridged fBM Overlay)
        s_comp = LayerStack(resolution=(512, 512))
        s_comp.add_layer(
            Layer(
                "perlin_fbm",
                name="Base Height",
                seed=42,
                params={"scale": 4.0, "octaves": 5, "brightness": -0.1},
            )
        )
        s_comp.add_layer(
            Layer(
                "voronoi",
                name="Fractured Stone",
                seed=77,
                blend_mode=BlendMode.HEIGHT_BLEND,
                opacity=0.9,
                height_contrast=0.12,
                params={"scale": 7.0, "jitter": 0.92, "mode": 3, "contrast": 1.2, "brightness": 0.1},
            )
        )
        s_comp.add_layer(
            Layer(
                "perlin_fbm",
                name="Micro Ridges",
                seed=99,
                blend_mode=BlendMode.OVERLAY,
                opacity=0.45,
                params={"scale": 16.0, "octaves": 5, "ridge": True, "contrast": 1.2},
            )
        )
        p_comp = eng.save_png(s_comp, OUTPUT_DIR / "phase1_composite_material.png")

    for path in (p_perlin, p_voronoi, p_comp):
        assert path.is_file()
        assert path.stat().st_size > 10_000
        with Image.open(path) as img:
            assert img.format == "PNG"
            assert img.size == (512, 512)
            assert img.mode == "RGBA"
            arr = np.asarray(img)
            assert float(arr[..., 0].std()) > 15.0, f"Generated PNG {path.name} has low contrast"
