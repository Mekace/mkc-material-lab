"""GPU Compute Engine orchestrating Ping-Pong FBO compositing and Dirty Flag caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import moderngl
import numpy as np
from PIL import Image

from core.context import GLContextManager
from core.custom_glsl import (
    CustomShaderStatus,
    coerce_custom_uniform_value,
    load_custom_glsl_source,
    parse_glsl_uniforms,
)
from core.fbo import LayerCache, PingPongFBO, RenderTarget
from core.layer import Layer, LayerStack
from core.palette import BUILTIN_RAMPS, ColorPalette, PaletteFileError, load_palette_file
from core.pbr import PBRChannel, PBRMapSet, PBRPipeline, PBRSettings
from core.schema import LayerCategory
from core.shader_loader import CompiledShader, ShaderLoader
from core.svg_loader import SVGLoadError, rasterize_svg


@dataclass
class _CachedImageTexture:
    path: str
    mtime_ns: int
    width: int
    height: int
    mean_luma: float
    texture: moderngl.Texture


@dataclass
class _CachedPaletteLUT:
    path: str
    mtime_ns: int
    count: int
    texture: moderngl.Texture


@dataclass
class _CachedSVGTexture:
    path: str
    mtime_ns: int
    width: int
    height: int
    texture: moderngl.Texture


@dataclass
class _CachedCustomShader:
    path: str
    mtime_ns: int
    compiled: CompiledShader | None
    status: CustomShaderStatus


@dataclass(frozen=True)
class RenderStats:
    """Telemetry recorded for every ComputeEngine.evaluate() call."""

    total_layers: int
    first_dirty_index: int | None
    generator_passes: int
    blend_passes: int
    skipped_layers: int
    cache_hit_full: bool
    resolution: tuple[int, int]


class ComputeEngine:
    """UI-independent ModernGL procedural texture evaluation engine.

    Uses RGBA32F (32-bit float) Ping-Pong framebuffers to chain layers without
    8-bit banding, paired with per-layer source & composite checkpoint caching
    so parameter edits only recompute the affected layer and layers above it.
    """

    def __init__(
        self,
        resolution: tuple[int, int] = (512, 512),
        *,
        enable_checkpoints: bool = True,
        shaders_dir: Path | str | None = None,
        backend: str | None = None,
        external_ctx: moderngl.Context | None = None,
    ) -> None:
        self._gl = GLContextManager(backend=backend, external_ctx=external_ctx)
        self._shaders = ShaderLoader(self._gl, shaders_dir=shaders_dir)
        self._ping_pong = PingPongFBO(self._gl.ctx, resolution[0], resolution[1])
        self._cache = LayerCache(
            self._gl.ctx,
            resolution[0],
            resolution[1],
            enable_checkpoints=enable_checkpoints,
        )
        self._last_stack_id: int | None = None
        self._last_layer_order: tuple[str, ...] = ()
        self._has_valid_output: bool = False
        self._last_stats: RenderStats | None = None
        self._released: bool = False
        # Phase 3 lazy resources: external image texture cache, De-Lighting FBOs & PBR pipeline
        self._image_cache: dict[str, _CachedImageTexture] = {}
        self._delight_blur_a: RenderTarget | None = None
        self._delight_blur_b: RenderTarget | None = None
        self._delight_out: RenderTarget | None = None
        self._pbr_pipeline: PBRPipeline | None = None
        # Phase 5 lazy resources: Lospec palette LUTs and rasterized SVG caches
        self._palette_cache: dict[str, _CachedPaletteLUT] = {}
        self._builtin_ramp_luts: dict[int, tuple[int, moderngl.Texture]] = {}
        self._svg_cache: dict[tuple[str, int, int], _CachedSVGTexture] = {}
        # Phase 6 lazy resources: u_time tracking and custom .frag shader cache
        self._last_time: float = 0.0
        self._custom_shaders: dict[str, _CachedCustomShader] = {}

    @property
    def gl_context(self) -> GLContextManager:
        return self._gl

    @property
    def shader_loader(self) -> ShaderLoader:
        return self._shaders

    @property
    def context_info(self) -> dict[str, str]:
        return self._gl.info

    @property
    def last_stats(self) -> RenderStats | None:
        return self._last_stats

    @property
    def output_target(self) -> RenderTarget:
        """Return the RGBA32F RenderTarget holding the most recent composite."""
        return self._ping_pong.read_target

    def _compute_start_index(
        self,
        stack: LayerStack,
        layers: list[Layer],
        resized: bool,
    ) -> int | None:
        """Determine the earliest layer index that must be re-evaluated."""
        current_order = tuple(layer.id for layer in layers)
        start_idx = stack.first_dirty_index()

        if resized or not self._has_valid_output:
            start_idx = 0
        elif self._last_stack_id != id(stack) or current_order != self._last_layer_order:
            # Find longest unchanged prefix between previous and current layer order
            prefix_len = 0
            for prev_id, curr_id in zip(self._last_layer_order, current_order):
                if prev_id != curr_id:
                    break
                prefix_len += 1
            if start_idx is None or prefix_len < start_idx:
                start_idx = prefix_len

        if start_idx is None:
            return None

        # If starting after layer 0 (or after tail deletion), verify checkpoint exists
        if start_idx > 0:
            checkpoint_idx = min(start_idx, len(layers)) - 1
            checkpoint_layer = layers[checkpoint_idx]
            if self._cache.get_composite_target(checkpoint_layer.id) is None:
                # Fall back to earliest missing checkpoint
                fallback = 0
                for idx in range(checkpoint_idx - 1, -1, -1):
                    if self._cache.get_composite_target(layers[idx].id) is not None:
                        fallback = idx + 1
                        break
                start_idx = fallback

        return start_idx

    def _mark_time_sensitive_layers_dirty(self, layers: list[Layer], time_val: float) -> None:
        """Invalidate only animated or custom GLSL layers when u_time advances."""
        if abs(time_val - self._last_time) <= 1e-6:
            return
        self._last_time = time_val
        for layer in layers:
            is_animated = layer.layer_type == "custom_glsl" or float(
                layer.params.get("anim_speed", 0.0)
            ) > 1e-4
            if is_animated:
                layer.source_dirty = True
                if layer.enabled:
                    layer.composite_dirty = True

    def evaluate(self, stack: LayerStack, *, time: float = 0.0) -> RenderTarget:
        """Evaluate the LayerStack on GPU and return the final RGBA32F RenderTarget."""
        if self._released:
            raise RuntimeError("ComputeEngine has already been released.")

        self._gl.make_current()
        loop_time = float(time) % 1.0
        width, height = stack.resolution
        layers = stack.layers
        total_layers = len(layers)
        self._mark_time_sensitive_layers_dirty(layers, loop_time)

        resized_pp = self._ping_pong.resize(width, height)
        resized_cache = self._cache.ensure_resolution(width, height)
        resized = resized_pp or resized_cache

        active_ids = {layer.id for layer in layers}
        self._cache.prune(active_ids)
        # Prune custom shaders belonging to deleted layers
        stale_custom = [lid for lid in self._custom_shaders if lid not in active_ids]
        for lid in stale_custom:
            entry = self._custom_shaders.pop(lid)
            if entry.compiled is not None:
                entry.compiled.release()

        if total_layers == 0:
            self._ping_pong.read_target.clear(0.0, 0.0, 0.0, 0.0)
            stack.clear_structure_dirty()
            self._last_stack_id = id(stack)
            self._last_layer_order = ()
            self._has_valid_output = True
            self._last_stats = RenderStats(
                total_layers=0,
                first_dirty_index=None,
                generator_passes=0,
                blend_passes=0,
                skipped_layers=0,
                cache_hit_full=False,
                resolution=(width, height),
            )
            return self._ping_pong.read_target

        start_idx = self._compute_start_index(stack, layers, resized)

        # Full cache hit: nothing changed since last evaluation
        if start_idx is None:
            stack.clear_structure_dirty()
            self._last_stats = RenderStats(
                total_layers=total_layers,
                first_dirty_index=None,
                generator_passes=0,
                blend_passes=0,
                skipped_layers=total_layers,
                cache_hit_full=True,
                resolution=(width, height),
            )
            return self._ping_pong.read_target

        # Tail removal case: all remaining layers are already cached up to the new top
        if start_idx >= total_layers:
            top_checkpoint = self._cache.get_composite_target(layers[-1].id)
            if top_checkpoint is not None:
                self._ping_pong.read_target.copy_from(top_checkpoint)
                stack.clear_structure_dirty()
                self._last_stack_id = id(stack)
                self._last_layer_order = tuple(layer.id for layer in layers)
                self._has_valid_output = True
                self._last_stats = RenderStats(
                    total_layers=total_layers,
                    first_dirty_index=start_idx,
                    generator_passes=0,
                    blend_passes=0,
                    skipped_layers=total_layers,
                    cache_hit_full=True,
                    resolution=(width, height),
                )
                return self._ping_pong.read_target
            start_idx = 0

        # Seed ping_pong.read_target from the checkpoint immediately before start_idx
        has_base = any(layer.enabled for layer in layers[:start_idx])
        if start_idx > 0 and has_base:
            prev_checkpoint = self._cache.get_composite_target(layers[start_idx - 1].id)
            assert prev_checkpoint is not None
            self._ping_pong.read_target.copy_from(prev_checkpoint)
        else:
            self._ping_pong.read_target.clear(0.0, 0.0, 0.0, 0.0)

        # Invalidate downstream composite checkpoints from start_idx onward
        self._cache.invalidate_composite_from(layer.id for layer in layers[start_idx:])

        blend_shader = self._shaders.get("blend.frag")
        generator_passes = 0
        blend_passes = 0
        ctx = self._gl.ctx
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)

        for idx in range(start_idx, total_layers):
            layer = layers[idx]

            if not layer.enabled:
                # Disabled layer passes through accumulated composite untouched
                self._cache.store_composite(layer.id, self._ping_pong.read_target)
                layer.composite_dirty = False
                continue

            # Step 1: Evaluate generator or filter shader into layer's RGBA32F source target
            source_target = self._cache.get_source_target(layer.id)
            is_filter = layer.spec.category == LayerCategory.FILTER

            if is_filter:
                # Filter layers depend on the accumulated upstream ping_pong.read_texture,
                # so they re-execute whenever evaluation reaches this index.
                filter_shader = self._shaders.get(layer.spec.shader_file)
                source_target.fbo.use()
                ctx.viewport = (0, 0, width, height)
                read_tex = self._ping_pong.read_texture
                prev_filter = read_tex.filter
                if layer.layer_type == "pixel_art":
                    read_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                read_tex.use(location=0)
                uniforms = layer.build_uniforms((width, height))
                uniforms["u_input"] = 0
                uniforms["u_time"] = loop_time

                if layer.layer_type == "color_ramp":
                    pal_count, pal_tex = self._resolve_color_ramp_lut(layer)
                    pal_tex.use(location=1)
                    uniforms["u_palette"] = 1
                    uniforms["u_palette_size"] = pal_count
                elif layer.layer_type == "pixel_art":
                    custom_count, custom_tex = self._resolve_pixel_art_palette(layer)
                    custom_tex.use(location=1)
                    uniforms["u_custom_palette"] = 1
                    uniforms["u_custom_palette_size"] = custom_count

                filter_shader.set_uniforms(uniforms)
                filter_shader.render()
                if layer.layer_type == "pixel_art":
                    read_tex.filter = prev_filter
                self._cache.mark_source_valid(layer.id)
                layer.source_dirty = False
                generator_passes += 1
            else:
                need_generate = layer.source_dirty or not self._cache.has_valid_source(layer.id)
                if layer.layer_type == "custom_glsl":
                    # Custom shaders using u_input depend on upstream pixels; always re-eval when reached
                    cached_cs = self._custom_shaders.get(layer.id)
                    if cached_cs is None or cached_cs.status.uses_input_texture:
                        need_generate = True
                    else:
                        # Auto-reload if the .frag file changed on disk
                        shader_path = str(layer.get_param("shader_path")).strip()
                        if shader_path and Path(shader_path).is_file():
                            if Path(shader_path).stat().st_mtime_ns != cached_cs.mtime_ns:
                                need_generate = True
                if need_generate:
                    if layer.layer_type == "image_input":
                        self._render_image_input_layer(layer, source_target, width, height)
                    elif layer.layer_type == "svg_mask":
                        self._render_svg_mask_layer(layer, source_target, width, height)
                    elif layer.layer_type == "custom_glsl":
                        self._render_custom_glsl_layer(
                            layer, source_target, width, height, loop_time
                        )
                    else:
                        gen_shader = self._shaders.get(layer.spec.shader_file)
                        source_target.fbo.use()
                        ctx.viewport = (0, 0, width, height)
                        uniforms = layer.build_uniforms((width, height))
                        uniforms["u_time"] = loop_time
                        gen_shader.set_uniforms(uniforms)
                        gen_shader.render()
                    self._cache.mark_source_valid(layer.id)
                    layer.source_dirty = False
                    generator_passes += 1

            # Step 2: Blend layer source onto ping_pong.read -> ping_pong.write, then swap
            custom_is_filter = False
            if layer.layer_type == "custom_glsl":
                cs_entry = self._custom_shaders.get(layer.id)
                custom_is_filter = bool(cs_entry is not None and cs_entry.status.uses_input_texture)
            self._ping_pong.write_fbo.use()
            ctx.viewport = (0, 0, width, height)
            self._ping_pong.read_texture.use(location=0)
            source_target.texture.use(location=1)
            blend_shader.set_uniforms(
                {
                    "u_base": 0,
                    "u_top": 1,
                    "u_blend_mode": int(layer.blend_mode),
                    "u_opacity": float(layer.opacity),
                    "u_height_contrast": float(layer.height_contrast),
                    "u_has_base": 1 if has_base else 0,
                    "u_is_filter": 1 if (is_filter or custom_is_filter) else 0,
                }
            )
            blend_shader.render()
            self._ping_pong.swap()
            has_base = True
            blend_passes += 1

            # Save composite checkpoint for future dirty-flag partial recomputation
            self._cache.store_composite(layer.id, self._ping_pong.read_target)
            layer.composite_dirty = False

        stack.clear_structure_dirty()
        self._last_stack_id = id(stack)
        self._last_layer_order = tuple(layer.id for layer in layers)
        self._has_valid_output = True
        self._last_stats = RenderStats(
            total_layers=total_layers,
            first_dirty_index=start_idx,
            generator_passes=generator_passes,
            blend_passes=blend_passes,
            skipped_layers=start_idx,
            cache_hit_full=False,
            resolution=(width, height),
        )
        return self._ping_pong.read_target

    def _upload_palette_lut(self, palette: ColorPalette) -> tuple[int, moderngl.Texture]:
        row = palette.to_rgba32f_row()
        count = row.shape[1]
        tex = self._gl.ctx.texture((count, 1), components=4, data=row.tobytes(), dtype="f4")
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        tex.repeat_x = False
        tex.repeat_y = False
        return count, tex

    def _get_builtin_ramp_lut(self, index: int) -> tuple[int, moderngl.Texture]:
        idx = max(0, min(len(BUILTIN_RAMPS) - 1, int(index)))
        if idx not in self._builtin_ramp_luts:
            self._builtin_ramp_luts[idx] = self._upload_palette_lut(BUILTIN_RAMPS[idx])
        return self._builtin_ramp_luts[idx]

    def _load_external_palette(self, path_str: str) -> _CachedPaletteLUT | None:
        clean = path_str.strip()
        if not clean:
            return None
        path = Path(clean)
        if not path.is_file():
            return None

        mtime_ns = path.stat().st_mtime_ns
        cached = self._palette_cache.get(clean)
        if cached is not None and cached.mtime_ns == mtime_ns:
            return cached

        try:
            palette = load_palette_file(path)
        except PaletteFileError:
            return None

        count, tex = self._upload_palette_lut(palette)
        if cached is not None:
            cached.texture.release()
        entry = _CachedPaletteLUT(path=clean, mtime_ns=mtime_ns, count=count, texture=tex)
        self._palette_cache[clean] = entry
        return entry

    def _resolve_color_ramp_lut(self, layer: Layer) -> tuple[int, moderngl.Texture]:
        preset_idx = int(layer.get_param("palette_preset"))
        pal_path = str(layer.get_param("palette_path"))
        # If Custom preset selected OR an explicit palette_path is loaded with custom mode
        if preset_idx >= len(BUILTIN_RAMPS) or (pal_path.strip() and preset_idx == len(BUILTIN_RAMPS)):
            loaded = self._load_external_palette(pal_path)
            if loaded is not None:
                return loaded.count, loaded.texture
            return self._get_builtin_ramp_lut(0)
        return self._get_builtin_ramp_lut(preset_idx)

    def _resolve_pixel_art_palette(self, layer: Layer) -> tuple[int, moderngl.Texture]:
        pal_path = str(layer.get_param("palette_path"))
        loaded = self._load_external_palette(pal_path)
        if loaded is not None:
            return loaded.count, loaded.texture
        # Bind valid fallback 1D LUT texture when no custom palette is loaded (count=0)
        _, fallback_tex = self._get_builtin_ramp_lut(0)
        return 0, fallback_tex

    def _load_svg_texture(
        self,
        path_str: str,
        width: int,
        height: int,
    ) -> _CachedSVGTexture | None:
        clean = path_str.strip()
        if not clean:
            return None
        path = Path(clean)
        if not path.is_file():
            return None

        mtime_ns = path.stat().st_mtime_ns
        key = (clean, width, height)
        cached = self._svg_cache.get(key)
        if cached is not None and cached.mtime_ns == mtime_ns:
            return cached

        try:
            rgba = rasterize_svg(path, width, height)
        except SVGLoadError:
            return None

        arr_gl = np.ascontiguousarray(np.flipud(rgba), dtype=np.float32)
        tex = self._gl.ctx.texture((width, height), components=4, data=arr_gl.tobytes(), dtype="f4")
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False

        if cached is not None:
            cached.texture.release()
        entry = _CachedSVGTexture(
            path=clean,
            mtime_ns=mtime_ns,
            width=width,
            height=height,
            texture=tex,
        )
        self._svg_cache[key] = entry
        return entry

    def _render_svg_mask_layer(
        self,
        layer: Layer,
        dest_target: RenderTarget,
        width: int,
        height: int,
    ) -> None:
        """Rasterize SVG -> compute separable Gaussian bevel -> render Mask/Embossed Badge/Worn Decal."""
        ctx = self._gl.ctx
        ctx.viewport = (0, 0, width, height)

        svg_path = str(layer.get_param("svg_path"))
        cached = self._load_svg_texture(svg_path, width, height)
        svg_shader = self._shaders.get("svg_mask.frag")

        if cached is None:
            dest_target.fbo.use()
            svg_shader.set_uniforms({"u_has_svg": 0})
            svg_shader.render()
            return

        # Compute smooth bevel distance slope using separable Gaussian blur
        self._ensure_delight_targets(width, height)
        assert self._delight_blur_a is not None and self._delight_blur_b is not None

        bevel_radius = int(layer.get_param("bevel_width"))
        texel = (1.0 / float(width), 1.0 / float(height))
        blur_shader = self._shaders.get("gaussian_blur.frag")

        self._delight_blur_a.fbo.use()
        cached.texture.use(location=0)
        blur_shader.set_uniforms(
            {
                "u_source": 0,
                "u_direction": (1.0, 0.0),
                "u_texel_size": texel,
                "u_radius": bevel_radius,
            }
        )
        blur_shader.render()

        self._delight_blur_b.fbo.use()
        self._delight_blur_a.texture.use(location=0)
        blur_shader.set_uniforms(
            {
                "u_source": 0,
                "u_direction": (0.0, 1.0),
                "u_texel_size": texel,
                "u_radius": bevel_radius,
            }
        )
        blur_shader.render()

        dest_target.fbo.use()
        cached.texture.use(location=0)
        self._delight_blur_b.texture.use(location=1)
        uniforms = layer.build_uniforms((width, height))
        uniforms["u_svg_tex"] = 0
        uniforms["u_svg_bevel"] = 1
        uniforms["u_has_svg"] = 1
        svg_shader.set_uniforms(uniforms)
        svg_shader.render()

    def _load_external_image(self, path_str: str) -> _CachedImageTexture | None:
        """Load a local image via Pillow into a cached RGBA32F ModernGL texture."""
        clean = path_str.strip()
        if not clean:
            return None
        path = Path(clean)
        if not path.is_file():
            return None

        mtime_ns = path.stat().st_mtime_ns
        cached = self._image_cache.get(clean)
        if cached is not None and cached.mtime_ns == mtime_ns:
            return cached

        with Image.open(path) as pil_img:
            rgba = pil_img.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.float32) / 255.0

        # Flip vertically so Pillow top-down matches OpenGL bottom-up UV origin
        arr_gl = np.ascontiguousarray(np.flipud(arr))
        h, w, _ = arr_gl.shape
        luma = arr_gl[..., 0] * 0.299 + arr_gl[..., 1] * 0.587 + arr_gl[..., 2] * 0.114
        mean_luma = float(np.mean(luma))

        tex = self._gl.ctx.texture((w, h), components=4, data=arr_gl.tobytes(), dtype="f4")
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False

        if cached is not None:
            cached.texture.release()

        entry = _CachedImageTexture(
            path=clean,
            mtime_ns=mtime_ns,
            width=w,
            height=h,
            mean_luma=mean_luma,
            texture=tex,
        )
        self._image_cache[clean] = entry
        return entry

    def _ensure_delight_targets(self, width: int, height: int) -> None:
        if self._delight_blur_a is None:
            self._delight_blur_a = RenderTarget(self._gl.ctx, width, height, repeat=False)
            self._delight_blur_b = RenderTarget(self._gl.ctx, width, height, repeat=False)
            self._delight_out = RenderTarget(self._gl.ctx, width, height, repeat=True)
        else:
            assert self._delight_blur_b is not None and self._delight_out is not None
            self._delight_blur_a.resize(width, height)
            self._delight_blur_b.resize(width, height)
            self._delight_out.resize(width, height)

    def _render_image_input_layer(
        self,
        layer: Layer,
        dest_target: RenderTarget,
        width: int,
        height: int,
    ) -> None:
        """Run Load -> De-Lighting (Frequency Separation) -> Auto-Seamless GPU pipeline."""
        ctx = self._gl.ctx
        ctx.viewport = (0, 0, width, height)

        image_path = str(layer.get_param("image_path"))
        cached = self._load_external_image(image_path)
        seamless_shader = self._shaders.get("image_seamless.frag")

        if cached is None:
            dest_target.fbo.use()
            seamless_shader.set_uniforms({"u_has_image": 0})
            seamless_shader.render()
            return

        delight_strength = float(layer.get_param("delight_strength"))
        highlight_suppress = float(layer.get_param("highlight_suppress"))
        shadow_lift = float(layer.get_param("shadow_lift"))
        delight_radius = int(layer.get_param("delight_radius"))

        needs_delight = (
            delight_strength > 1e-4 or highlight_suppress > 1e-4 or shadow_lift > 1e-4
        )

        if needs_delight:
            self._ensure_delight_targets(width, height)
            assert (
                self._delight_blur_a is not None
                and self._delight_blur_b is not None
                and self._delight_out is not None
            )

            # Clamp edges during blur so opposite-side shadows never bleed before seamless pass
            cached.texture.repeat_x = False
            cached.texture.repeat_y = False
            texel = (1.0 / float(width), 1.0 / float(height))
            blur_shader = self._shaders.get("gaussian_blur.frag")

            # Horizontal Gaussian pass
            self._delight_blur_a.fbo.use()
            cached.texture.use(location=0)
            blur_shader.set_uniforms(
                {
                    "u_source": 0,
                    "u_direction": (1.0, 0.0),
                    "u_texel_size": texel,
                    "u_radius": delight_radius,
                }
            )
            blur_shader.render()

            # Vertical Gaussian pass -> low-frequency illumination map
            self._delight_blur_b.fbo.use()
            self._delight_blur_a.texture.use(location=0)
            blur_shader.set_uniforms(
                {
                    "u_source": 0,
                    "u_direction": (0.0, 1.0),
                    "u_texel_size": texel,
                    "u_radius": delight_radius,
                }
            )
            blur_shader.render()

            # Frequency-separation De-Lighting pass
            delight_shader = self._shaders.get("delight.frag")
            self._delight_out.fbo.use()
            cached.texture.use(location=0)
            self._delight_blur_b.texture.use(location=1)
            delight_shader.set_uniforms(
                {
                    "u_source": 0,
                    "u_lowpass": 1,
                    "u_mean_luma": cached.mean_luma,
                    "u_delight_strength": delight_strength,
                    "u_highlight_suppress": highlight_suppress,
                    "u_shadow_lift": shadow_lift,
                }
            )
            delight_shader.render()
            seamless_input_tex = self._delight_out.texture
        else:
            seamless_input_tex = cached.texture

        # Auto-Seamless 4-quadrant offset & edge blend pass
        seamless_input_tex.repeat_x = True
        seamless_input_tex.repeat_y = True
        dest_target.fbo.use()
        seamless_input_tex.use(location=0)
        uniforms = layer.build_uniforms((width, height))
        uniforms["u_source"] = 0
        uniforms["u_has_image"] = 1
        seamless_shader.set_uniforms(uniforms)
        seamless_shader.render()

    def compile_custom_shader(
        self,
        layer: Layer,
        *,
        force_reload: bool = False,
    ) -> CustomShaderStatus:
        """Load, parse uniforms, and live-compile an external .frag shader for a layer."""
        self._gl.make_current()
        path_str = str(layer.get_param("shader_path")).strip()
        existing = self._custom_shaders.get(layer.id)

        if not path_str:
            if existing is not None and existing.compiled is not None:
                existing.compiled.release()
            status = CustomShaderStatus(
                path="",
                ok=False,
                log="Harici bir .frag GLSL shader dosyası seçin veya sürükleyip bırakın.",
            )
            self._custom_shaders[layer.id] = _CachedCustomShader("", 0, None, status)
            return status

        src_path = Path(path_str)
        if not src_path.is_file():
            if existing is not None and existing.compiled is not None:
                existing.compiled.release()
            status = CustomShaderStatus(
                path=path_str,
                ok=False,
                log=f"Shader dosyası bulunamadı: {path_str}",
            )
            self._custom_shaders[layer.id] = _CachedCustomShader(path_str, 0, None, status)
            return status

        mtime_ns = src_path.stat().st_mtime_ns
        if (
            not force_reload
            and existing is not None
            and existing.path == path_str
            and existing.mtime_ns == mtime_ns
        ):
            return existing.status

        if existing is not None and existing.compiled is not None:
            existing.compiled.release()

        try:
            frag_src = load_custom_glsl_source(src_path)
            uniform_specs, uses_input = parse_glsl_uniforms(frag_src)
        except Exception as exc:  # noqa: BLE001
            status = CustomShaderStatus(path=path_str, ok=False, log=f"Okuma hatası: {exc}")
            self._custom_shaders[layer.id] = _CachedCustomShader(path_str, mtime_ns, None, status)
            return status

        vert_src = (self._shaders.shaders_dir / "fullscreen.vert").read_text(encoding="utf-8")
        try:
            program = self._gl.ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)
            vao = self._gl.create_fullscreen_vao(program)
            compiled = CompiledShader(
                program=program,
                vao=vao,
                vertex_name="fullscreen.vert",
                fragment_name=src_path.name,
            )
            status = CustomShaderStatus(
                path=path_str,
                ok=True,
                uses_input_texture=uses_input,
                uniform_specs=uniform_specs,
                log=f"Derleme başarılı: {src_path.name} ({len(uniform_specs)} uniform algılandı)",
            )
            self._custom_shaders[layer.id] = _CachedCustomShader(
                path_str, mtime_ns, compiled, status
            )
            return status
        except Exception as exc:  # noqa: BLE001
            status = CustomShaderStatus(
                path=path_str,
                ok=False,
                uses_input_texture=uses_input,
                uniform_specs=uniform_specs,
                log=f"GLSL Derleme Hatası ({src_path.name}):\n{exc}",
            )
            self._custom_shaders[layer.id] = _CachedCustomShader(path_str, mtime_ns, None, status)
            return status

    def get_custom_shader_status(self, layer_id: str) -> CustomShaderStatus | None:
        entry = self._custom_shaders.get(layer_id)
        return entry.status if entry is not None else None

    def reload_custom_shader(self, layer: Layer) -> CustomShaderStatus:
        status = self.compile_custom_shader(layer, force_reload=True)
        layer.source_dirty = True
        if layer.enabled:
            layer.composite_dirty = True
        return status

    def _render_custom_glsl_layer(
        self,
        layer: Layer,
        dest_target: RenderTarget,
        width: int,
        height: int,
        loop_time: float,
    ) -> None:
        """Compile (if needed) and execute a user-provided .frag GLSL shader."""
        status = self.compile_custom_shader(layer, force_reload=False)
        entry = self._custom_shaders.get(layer.id)

        if not status.ok or entry is None or entry.compiled is None:
            # Visual diagnostic fallback: dark ember when compile error, charcoal when empty
            if status.path:
                dest_target.clear(0.24, 0.05, 0.04, 1.0)
            else:
                dest_target.clear(0.08, 0.09, 0.12, 1.0)
            return

        compiled = entry.compiled
        dest_target.fbo.use()
        self._gl.ctx.viewport = (0, 0, width, height)

        uniforms: dict[str, Any] = {
            "u_resolution": (float(width), float(height)),
            "u_time": float(loop_time),
            "u_seed": int(layer.seed),
        }
        if status.uses_input_texture:
            self._ping_pong.read_texture.use(location=0)
            uniforms["u_input"] = 0

        for spec in status.uniform_specs:
            raw_val = layer.get_custom_uniform(spec.name, spec.default)
            val = coerce_custom_uniform_value(spec, raw_val)
            uniforms[spec.name] = val

        compiled.set_uniforms(uniforms)
        compiled.render()

    def derive_pbr(
        self,
        stack: LayerStack,
        settings: PBRSettings,
        *,
        time: float = 0.0,
    ) -> PBRMapSet:
        """Evaluate the LayerStack and derive Albedo, Normal, Roughness, AO, and Metallic."""
        source_target = self.evaluate(stack, time=time)
        if self._pbr_pipeline is None:
            self._pbr_pipeline = PBRPipeline(self._gl, self._shaders, stack.resolution)
        return self._pbr_pipeline.derive(source_target, settings)

    def render_pbr_channel_to_numpy(
        self,
        stack: LayerStack,
        settings: PBRSettings,
        channel: PBRChannel,
        *,
        flip_y: bool = True,
        time: float = 0.0,
    ) -> np.ndarray:
        """Evaluate stack + PBR pipeline and read a specific PBR channel as float32 RGBA."""
        if channel == PBRChannel.COMPOSITE:
            return self.render_to_numpy(stack, flip_y=flip_y, time=time)
        maps = self.derive_pbr(stack, settings, time=time)
        return maps.get(channel).read_numpy(flip_y=flip_y)

    def save_channel_png(
        self,
        stack: LayerStack,
        settings: PBRSettings,
        channel: PBRChannel,
        path: str | Path,
        *,
        time: float = 0.0,
    ) -> Path:
        """Export any derived PBR channel (or composite) to an 8-bit RGBA PNG."""
        arr = self.render_pbr_channel_to_numpy(stack, settings, channel, flip_y=True, time=time)
        clamped = np.clip(arr, 0.0, 1.0)
        u8 = np.rint(clamped * 255.0).astype(np.uint8)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(u8, mode="RGBA").save(out_path, format="PNG")
        return out_path

    def render_to_numpy(
        self,
        stack: LayerStack,
        *,
        flip_y: bool = True,
        time: float = 0.0,
    ) -> np.ndarray:
        """Evaluate stack and return a (H, W, 4) float32 RGBA array."""
        target = self.evaluate(stack, time=time)
        return target.read_numpy(flip_y=flip_y)

    def render_to_pil(
        self,
        stack: LayerStack,
        *,
        mode: str = "RGBA",
        time: float = 0.0,
    ) -> Image.Image:
        """Evaluate stack and convert the RGBA32F output into an 8-bit Pillow Image."""
        arr = self.render_to_numpy(stack, flip_y=True, time=time)
        clamped = np.clip(arr, 0.0, 1.0)
        u8 = np.rint(clamped * 255.0).astype(np.uint8)
        img = Image.fromarray(u8, mode="RGBA")
        if mode != "RGBA":
            return img.convert(mode)
        return img

    def save_png(self, stack: LayerStack, path: str | Path, *, time: float = 0.0) -> Path:
        """Render the LayerStack and write an 8-bit RGBA PNG image to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img = self.render_to_pil(stack, mode="RGBA", time=time)
        img.save(out_path, format="PNG")
        return out_path

    def release(self) -> None:
        """Release all GPU FBOs, textures, compiled shaders, and ModernGL context."""
        if self._released:
            return
        self._gl.make_current()
        self._released = True
        if self._pbr_pipeline is not None:
            self._pbr_pipeline.release()
            self._pbr_pipeline = None
        for target in (self._delight_blur_a, self._delight_blur_b, self._delight_out):
            if target is not None:
                target.release()
        self._delight_blur_a = None
        self._delight_blur_b = None
        self._delight_out = None
        for cached in self._image_cache.values():
            cached.texture.release()
        self._image_cache.clear()
        for cached_pal in self._palette_cache.values():
            cached_pal.texture.release()
        self._palette_cache.clear()
        for _, lut_tex in self._builtin_ramp_luts.values():
            lut_tex.release()
        self._builtin_ramp_luts.clear()
        for cached_svg in self._svg_cache.values():
            cached_svg.texture.release()
        self._svg_cache.clear()
        for cached_cs in self._custom_shaders.values():
            if cached_cs.compiled is not None:
                cached_cs.compiled.release()
        self._custom_shaders.clear()
        self._cache.release()
        self._ping_pong.release()
        self._shaders.release()
        self._gl.release()

    def __enter__(self) -> ComputeEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()
