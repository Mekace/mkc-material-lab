"""GPU PBR Map Derivation Pipeline (Albedo, Normal, Roughness, AO, Metallic)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import moderngl

from core.context import GLContextManager
from core.fbo import RenderTarget
from core.shader_loader import ShaderLoader


class PBRChannel(str, Enum):
    COMPOSITE = "composite"
    ALBEDO = "albedo"
    NORMAL = "normal"
    ROUGHNESS = "roughness"
    AO = "ao"
    METALLIC = "metallic"

    @property
    def label(self) -> str:
        return _CHANNEL_LABELS[self]


_CHANNEL_LABELS: dict[PBRChannel, str] = {
    PBRChannel.COMPOSITE: "Height",
    PBRChannel.ALBEDO: "Albedo",
    PBRChannel.NORMAL: "Normal",
    PBRChannel.ROUGHNESS: "Roughness",
    PBRChannel.AO: "AO",
    PBRChannel.METALLIC: "Metallic",
}


@dataclass
class PBRSettings:
    """Declarative PBR derivation parameters persisted in project JSON metadata."""

    normal_strength: float = 3.0
    normal_kernel: int = 1  # 0: Sobel, 1: Scharr
    normal_flip_y: bool = False  # False: OpenGL (+Y), True: DirectX (-Y)

    roughness_base: float = 0.55
    roughness_contrast: float = 1.0
    roughness_invert: bool = True
    roughness_min: float = 0.08
    roughness_max: float = 0.95

    metallic: float = 0.0

    ao_radius: float = 14.0
    ao_strength: float = 1.35
    ao_bias: float = 0.02

    albedo_tint_strength: float = 0.0
    albedo_color_dark: tuple[float, float, float] = (0.14, 0.13, 0.12)
    albedo_color_light: tuple[float, float, float] = (0.78, 0.74, 0.69)

    def to_dict(self) -> dict[str, Any]:
        return {
            "normal_strength": float(self.normal_strength),
            "normal_kernel": int(self.normal_kernel),
            "normal_flip_y": bool(self.normal_flip_y),
            "roughness_base": float(self.roughness_base),
            "roughness_contrast": float(self.roughness_contrast),
            "roughness_invert": bool(self.roughness_invert),
            "roughness_min": float(self.roughness_min),
            "roughness_max": float(self.roughness_max),
            "metallic": float(self.metallic),
            "ao_radius": float(self.ao_radius),
            "ao_strength": float(self.ao_strength),
            "ao_bias": float(self.ao_bias),
            "albedo_tint_strength": float(self.albedo_tint_strength),
            "albedo_color_dark": list(self.albedo_color_dark),
            "albedo_color_light": list(self.albedo_color_light),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PBRSettings:
        if not isinstance(data, dict):
            return cls()
        defaults = cls()

        def _rgb(key: str, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
            raw = data.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) >= 3:
                return (float(raw[0]), float(raw[1]), float(raw[2]))
            return fallback

        return cls(
            normal_strength=float(data.get("normal_strength", defaults.normal_strength)),
            normal_kernel=int(data.get("normal_kernel", defaults.normal_kernel)),
            normal_flip_y=bool(data.get("normal_flip_y", defaults.normal_flip_y)),
            roughness_base=float(data.get("roughness_base", defaults.roughness_base)),
            roughness_contrast=float(data.get("roughness_contrast", defaults.roughness_contrast)),
            roughness_invert=bool(data.get("roughness_invert", defaults.roughness_invert)),
            roughness_min=float(data.get("roughness_min", defaults.roughness_min)),
            roughness_max=float(data.get("roughness_max", defaults.roughness_max)),
            metallic=float(data.get("metallic", defaults.metallic)),
            ao_radius=float(data.get("ao_radius", defaults.ao_radius)),
            ao_strength=float(data.get("ao_strength", defaults.ao_strength)),
            ao_bias=float(data.get("ao_bias", defaults.ao_bias)),
            albedo_tint_strength=float(
                data.get("albedo_tint_strength", defaults.albedo_tint_strength)
            ),
            albedo_color_dark=_rgb("albedo_color_dark", defaults.albedo_color_dark),
            albedo_color_light=_rgb("albedo_color_light", defaults.albedo_color_light),
        )


@dataclass(frozen=True)
class PBRMapSet:
    """Collection of GPU RGBA32F RenderTargets for a derived PBR material."""

    height: RenderTarget
    albedo: RenderTarget
    normal: RenderTarget
    roughness: RenderTarget
    ao: RenderTarget
    metallic: RenderTarget

    def get(self, channel: PBRChannel) -> RenderTarget:
        if channel == PBRChannel.COMPOSITE:
            return self.height
        if channel == PBRChannel.ALBEDO:
            return self.albedo
        if channel == PBRChannel.NORMAL:
            return self.normal
        if channel == PBRChannel.ROUGHNESS:
            return self.roughness
        if channel == PBRChannel.AO:
            return self.ao
        if channel == PBRChannel.METALLIC:
            return self.metallic
        raise KeyError(f"Unsupported PBR channel: {channel}")


class PBRPipeline:
    """Derives Albedo, Normal (Sobel/Scharr), Roughness, AO, and Metallic in RGBA32F."""

    def __init__(
        self,
        gl: GLContextManager,
        shaders: ShaderLoader,
        resolution: tuple[int, int] = (512, 512),
    ) -> None:
        self._gl = gl
        self._shaders = shaders
        w, h = resolution
        self._albedo = RenderTarget(gl.ctx, w, h)
        self._normal = RenderTarget(gl.ctx, w, h)
        self._roughness = RenderTarget(gl.ctx, w, h)
        self._ao = RenderTarget(gl.ctx, w, h)
        self._metallic = RenderTarget(gl.ctx, w, h)
        self._released = False

    def derive(self, source_target: RenderTarget, settings: PBRSettings) -> PBRMapSet:
        """Compute all PBR maps on GPU from an RGBA32F source/height RenderTarget."""
        if self._released:
            raise RuntimeError("PBRPipeline has already been released.")

        self._gl.make_current()
        w, h = source_target.size
        for target in (self._albedo, self._normal, self._roughness, self._ao, self._metallic):
            target.resize(w, h)

        ctx = self._gl.ctx
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.viewport = (0, 0, w, h)
        texel = (1.0 / float(w), 1.0 / float(h))

        # 1. Albedo
        albedo_shader = self._shaders.get("pbr_albedo.frag")
        self._albedo.fbo.use()
        source_target.texture.use(location=0)
        albedo_shader.set_uniforms(
            {
                "u_source": 0,
                "u_output_mode": 0,
                "u_tint_strength": float(settings.albedo_tint_strength),
                "u_color_dark": tuple(float(c) for c in settings.albedo_color_dark),
                "u_color_light": tuple(float(c) for c in settings.albedo_color_light),
                "u_metallic_base": float(settings.metallic),
            }
        )
        albedo_shader.render()

        # 2. Metallic
        self._metallic.fbo.use()
        source_target.texture.use(location=0)
        albedo_shader.set_uniforms(
            {
                "u_source": 0,
                "u_output_mode": 1,
                "u_metallic_base": float(settings.metallic),
            }
        )
        albedo_shader.render()

        # 3. Normal (Sobel / Scharr)
        normal_shader = self._shaders.get("pbr_normal.frag")
        self._normal.fbo.use()
        source_target.texture.use(location=0)
        normal_shader.set_uniforms(
            {
                "u_height": 0,
                "u_texel_size": texel,
                "u_strength": float(settings.normal_strength),
                "u_kernel": int(settings.normal_kernel),
                "u_flip_y": 1 if settings.normal_flip_y else 0,
            }
        )
        normal_shader.render()

        # 4. Roughness
        rough_shader = self._shaders.get("pbr_roughness.frag")
        self._roughness.fbo.use()
        source_target.texture.use(location=0)
        rough_shader.set_uniforms(
            {
                "u_height": 0,
                "u_base": float(settings.roughness_base),
                "u_contrast": float(settings.roughness_contrast),
                "u_invert": 1 if settings.roughness_invert else 0,
                "u_min_roughness": float(settings.roughness_min),
                "u_max_roughness": float(settings.roughness_max),
            }
        )
        rough_shader.render()

        # 5. Ambient Occlusion (Horizon-based heightfield AO)
        ao_shader = self._shaders.get("pbr_ao.frag")
        self._ao.fbo.use()
        source_target.texture.use(location=0)
        ao_shader.set_uniforms(
            {
                "u_height": 0,
                "u_texel_size": texel,
                "u_radius": float(settings.ao_radius),
                "u_strength": float(settings.ao_strength),
                "u_bias": float(settings.ao_bias),
            }
        )
        ao_shader.render()

        return PBRMapSet(
            height=source_target,
            albedo=self._albedo,
            normal=self._normal,
            roughness=self._roughness,
            ao=self._ao,
            metallic=self._metallic,
        )

    def release(self) -> None:
        if self._released:
            return
        self._gl.make_current()
        self._released = True
        for target in (self._albedo, self._normal, self._roughness, self._ao, self._metallic):
            target.release()
