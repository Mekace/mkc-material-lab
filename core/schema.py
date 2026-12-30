"""Declarative layer and parameter schemas for MKC's Material Lab.

Each layer type defines its shader file and typed parameter specifications so
both the GPU compute engine and the future PySide6 dynamic inspector share a
single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any


class ParamType(str, Enum):
    FLOAT = "float"
    INT = "int"
    BOOL = "bool"
    ENUM = "enum"
    COLOR = "color"
    SEED = "seed"
    PATH = "path"


class BlendMode(IntEnum):
    NORMAL = 0
    MULTIPLY = 1
    ADD = 2
    SCREEN = 3
    OVERLAY = 4
    HEIGHT_BLEND = 5

    @property
    def display_name(self) -> str:
        return _BLEND_MODE_LABELS[self]

    @classmethod
    def from_name(cls, name: str) -> BlendMode:
        normalized = name.strip().upper().replace(" ", "_").replace("-", "_")
        return cls[normalized]


_BLEND_MODE_LABELS: dict[BlendMode, str] = {
    BlendMode.NORMAL: "Normal",
    BlendMode.MULTIPLY: "Multiply",
    BlendMode.ADD: "Add",
    BlendMode.SCREEN: "Screen",
    BlendMode.OVERLAY: "Overlay",
    BlendMode.HEIGHT_BLEND: "Height Blend",
}


class LayerCategory(str, Enum):
    GENERATOR = "generator"
    FILTER = "filter"


@dataclass(frozen=True)
class ParamSpec:
    """Typed parameter definition mapped directly to a GLSL uniform (`u_<name>`)."""

    name: str
    label: str
    param_type: ParamType
    default: Any
    min_value: float | int | None = None
    max_value: float | int | None = None
    step: float | int | None = None
    choices: tuple[str, ...] = ()
    description: str = ""

    @property
    def uniform_name(self) -> str:
        return f"u_{self.name}"

    def coerce(self, value: Any) -> Any:
        """Validate and coerce an arbitrary input value into this parameter's type."""
        if self.param_type == ParamType.FLOAT:
            v = float(value)
            if self.min_value is not None:
                v = max(float(self.min_value), v)
            if self.max_value is not None:
                v = min(float(self.max_value), v)
            return v

        if self.param_type in (ParamType.INT, ParamType.SEED):
            v = int(round(float(value))) if isinstance(value, float) else int(value)
            if self.min_value is not None:
                v = max(int(self.min_value), v)
            if self.max_value is not None:
                v = min(int(self.max_value), v)
            return v

        if self.param_type == ParamType.BOOL:
            return bool(value)

        if self.param_type == ParamType.ENUM:
            if isinstance(value, str):
                lower = value.strip().lower()
                for idx, choice in enumerate(self.choices):
                    if choice.lower() == lower:
                        return idx
                raise ValueError(
                    f"Invalid enum choice '{value}' for '{self.name}'. "
                    f"Expected one of {self.choices}."
                )
            idx = int(value)
            if self.choices and not (0 <= idx < len(self.choices)):
                raise ValueError(
                    f"Enum index {idx} out of range for '{self.name}' "
                    f"(0..{len(self.choices) - 1})."
                )
            return idx

        if self.param_type == ParamType.COLOR:
            if not isinstance(value, (list, tuple)) or len(value) not in (3, 4):
                raise ValueError(f"Color parameter '{self.name}' requires 3 or 4 floats.")
            return tuple(float(c) for c in value)

        if self.param_type == ParamType.PATH:
            return str(value)

        return value

    def to_uniform_value(self, value: Any) -> Any:
        """Convert Python parameter value into a ModernGL-compatible uniform value."""
        if self.param_type == ParamType.BOOL:
            return 1 if bool(value) else 0
        if self.param_type in (ParamType.INT, ParamType.SEED, ParamType.ENUM):
            return int(value)
        if self.param_type == ParamType.FLOAT:
            return float(value)
        return value


@dataclass(frozen=True)
class LayerTypeSpec:
    """Metadata and parameter schema for a procedural layer type."""

    type_id: str
    display_name: str
    category: LayerCategory
    shader_file: str
    params: tuple[ParamSpec, ...]

    def default_params(self) -> dict[str, Any]:
        return {spec.name: spec.default for spec in self.params}

    def get_param_spec(self, name: str) -> ParamSpec:
        for spec in self.params:
            if spec.name == name:
                return spec
        raise KeyError(f"Unknown parameter '{name}' for layer type '{self.type_id}'.")


LAYER_REGISTRY: dict[str, LayerTypeSpec] = {
    "perlin_fbm": LayerTypeSpec(
        type_id="perlin_fbm",
        display_name="Perlin / fBM Noise",
        category=LayerCategory.GENERATOR,
        shader_file="perlin_fbm.frag",
        params=(
            ParamSpec(
                name="scale",
                label="Scale",
                param_type=ParamType.FLOAT,
                default=8.0,
                min_value=1.0,
                max_value=64.0,
                step=1.0,
                description="Base lattice frequency (rounded to integer period when seamless).",
            ),
            ParamSpec(
                name="octaves",
                label="Octaves",
                param_type=ParamType.INT,
                default=5,
                min_value=1,
                max_value=12,
                step=1,
                description="Number of fractal noise octaves.",
            ),
            ParamSpec(
                name="persistence",
                label="Persistence",
                param_type=ParamType.FLOAT,
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                description="Amplitude decay factor per octave.",
            ),
            ParamSpec(
                name="lacunarity",
                label="Lacunarity",
                param_type=ParamType.FLOAT,
                default=2.0,
                min_value=1.0,
                max_value=4.0,
                step=0.1,
                description="Frequency multiplier per octave.",
            ),
            ParamSpec(
                name="ridge",
                label="Ridged Multifractal",
                param_type=ParamType.BOOL,
                default=False,
                description="Fold absolute noise values to create sharp ridges.",
            ),
            ParamSpec(
                name="offset_x",
                label="Offset X",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-10.0,
                max_value=10.0,
                step=0.01,
                description="Horizontal UV offset.",
            ),
            ParamSpec(
                name="offset_y",
                label="Offset Y",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-10.0,
                max_value=10.0,
                step=0.01,
                description="Vertical UV offset.",
            ),
            ParamSpec(
                name="contrast",
                label="Contrast",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.1,
                max_value=4.0,
                step=0.05,
                description="Output contrast around midpoint 0.5.",
            ),
            ParamSpec(
                name="brightness",
                label="Brightness",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Additive brightness shift.",
            ),
            ParamSpec(
                name="invert",
                label="Invert",
                param_type=ParamType.BOOL,
                default=False,
                description="Invert output values (1 - x).",
            ),
            ParamSpec(
                name="seamless",
                label="Seamless Tiling",
                param_type=ParamType.BOOL,
                default=True,
                description="Wrap noise lattice periodically for seamless 3x3 tiling.",
            ),
            ParamSpec(
                name="anim_speed",
                label="Loop Speed (Cycles)",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=8.0,
                step=1.0,
                description="Seamless u_time loop cycles per animation period (0 = static).",
            ),
        ),
    ),
    "voronoi": LayerTypeSpec(
        type_id="voronoi",
        display_name="Voronoi / Worley Noise",
        category=LayerCategory.GENERATOR,
        shader_file="voronoi.frag",
        params=(
            ParamSpec(
                name="scale",
                label="Scale",
                param_type=ParamType.FLOAT,
                default=6.0,
                min_value=1.0,
                max_value=64.0,
                step=1.0,
                description="Cell grid frequency (integer period when seamless).",
            ),
            ParamSpec(
                name="jitter",
                label="Jitter",
                param_type=ParamType.FLOAT,
                default=0.85,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                description="Random displacement of cell feature points (0 = regular grid).",
            ),
            ParamSpec(
                name="mode",
                label="Output Mode",
                param_type=ParamType.ENUM,
                default=0,
                choices=(
                    "F1 (Cells)",
                    "F2 (Secondary)",
                    "F2 - F1 (Cracks)",
                    "Edge Distance",
                    "Cell ID",
                ),
                description="Voronoi distance or cell identifier output mode.",
            ),
            ParamSpec(
                name="metric",
                label="Distance Metric",
                param_type=ParamType.ENUM,
                default=0,
                choices=("Euclidean", "Manhattan", "Chebyshev"),
                description="Distance metric used to evaluate nearest feature points.",
            ),
            ParamSpec(
                name="offset_x",
                label="Offset X",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-10.0,
                max_value=10.0,
                step=0.01,
                description="Horizontal UV offset.",
            ),
            ParamSpec(
                name="offset_y",
                label="Offset Y",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-10.0,
                max_value=10.0,
                step=0.01,
                description="Vertical UV offset.",
            ),
            ParamSpec(
                name="contrast",
                label="Contrast",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.1,
                max_value=4.0,
                step=0.05,
                description="Output contrast around midpoint 0.5.",
            ),
            ParamSpec(
                name="brightness",
                label="Brightness",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Additive brightness shift.",
            ),
            ParamSpec(
                name="invert",
                label="Invert",
                param_type=ParamType.BOOL,
                default=False,
                description="Invert output values (1 - x).",
            ),
            ParamSpec(
                name="seamless",
                label="Seamless Tiling",
                param_type=ParamType.BOOL,
                default=True,
                description="Wrap Voronoi cell grid periodically for seamless tiling.",
            ),
            ParamSpec(
                name="anim_speed",
                label="Loop Speed (Cycles)",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=8.0,
                step=1.0,
                description="Seamless u_time orbital loop cycles per animation period (0 = static).",
            ),
        ),
    ),
    "image_input": LayerTypeSpec(
        type_id="image_input",
        display_name="External Image (Seamless + De-Light)",
        category=LayerCategory.GENERATOR,
        shader_file="image_seamless.frag",
        params=(
            ParamSpec(
                name="image_path",
                label="Image File",
                param_type=ParamType.PATH,
                default="",
                description="Local PNG/JPG/TGA/TIFF/WEBP image loaded from disk (no AI/API).",
            ),
            ParamSpec(
                name="scale",
                label="UV Scale",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.25,
                max_value=8.0,
                step=0.05,
                description="Texture repeat scale.",
            ),
            ParamSpec(
                name="offset_x",
                label="Offset X",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Horizontal UV offset.",
            ),
            ParamSpec(
                name="offset_y",
                label="Offset Y",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Vertical UV offset.",
            ),
            ParamSpec(
                name="auto_seamless",
                label="Auto Seamless (Offset + Blend)",
                param_type=ParamType.BOOL,
                default=True,
                description="Make arbitrary photos seamlessly tileable via 4-quadrant offset blending.",
            ),
            ParamSpec(
                name="seam_blend",
                label="Seam Feather",
                param_type=ParamType.FLOAT,
                default=0.25,
                min_value=0.05,
                max_value=0.5,
                step=0.01,
                description="Edge feather width used by Auto Seamless blending.",
            ),
            ParamSpec(
                name="blend_sharpness",
                label="Seam Contrast",
                param_type=ParamType.FLOAT,
                default=0.35,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                description="Height-aware seam sharpness to reduce ghosting along cracks/edges.",
            ),
            ParamSpec(
                name="delight_strength",
                label="De-Lighting Strength",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Frequency-separation high-pass illumination removal (levels uneven lighting).",
            ),
            ParamSpec(
                name="delight_radius",
                label="De-Lighting Radius (px)",
                param_type=ParamType.INT,
                default=20,
                min_value=4,
                max_value=64,
                step=1,
                description="Low-pass blur radius separating lighting gradients from surface detail.",
            ),
            ParamSpec(
                name="highlight_suppress",
                label="Highlight Suppress",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Soft-knee suppression of harsh specular glare hotspots.",
            ),
            ParamSpec(
                name="shadow_lift",
                label="Shadow Lift",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Lift harsh cast shadows without washing out midtones.",
            ),
            ParamSpec(
                name="contrast",
                label="Contrast",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.1,
                max_value=3.0,
                step=0.05,
                description="Output contrast around 0.5 midpoint.",
            ),
            ParamSpec(
                name="brightness",
                label="Brightness",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Additive brightness shift.",
            ),
            ParamSpec(
                name="grayscale",
                label="Convert to Grayscale",
                param_type=ParamType.BOOL,
                default=False,
                description="Convert loaded RGB image to luminance for height-map workflows.",
            ),
        ),
    ),
    "pixel_art": LayerTypeSpec(
        type_id="pixel_art",
        display_name="Pixel Art (Quantize + Bayer)",
        category=LayerCategory.FILTER,
        shader_file="pixel_art.frag",
        params=(
            ParamSpec(
                name="pixel_resolution",
                label="Pixel Grid",
                param_type=ParamType.ENUM,
                default=3,  # 64x64
                choices=("Canvas Native", "16 × 16", "32 × 32", "64 × 64", "128 × 128"),
                description="Nearest-neighbor pixelation grid (use Canvas Native with locked 16..128 resolution).",
            ),
            ParamSpec(
                name="dither_mode",
                label="Bayer Dithering",
                param_type=ParamType.ENUM,
                default=2,  # Bayer 4x4
                choices=("None", "Bayer 2×2", "Bayer 4×4", "Bayer 8×8"),
                description="Ordered Bayer threshold matrix aligned to pixel art cells.",
            ),
            ParamSpec(
                name="dither_strength",
                label="Dither Strength",
                param_type=ParamType.FLOAT,
                default=0.75,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Ordered dithering intensity.",
            ),
            ParamSpec(
                name="palette_mode",
                label="Palette Mode",
                param_type=ParamType.ENUM,
                default=5,  # MKC Ember (8)
                choices=(
                    "Uniform RGB Levels",
                    "Grayscale Steps",
                    "Game Boy DMG (4)",
                    "PICO-8 (16)",
                    "Endesga (16)",
                    "MKC Ember (8)",
                    "Custom Palette (.hex/.gpl/.pal)",
                ),
                description="Quantization palette mode or imported Lospec .hex/.gpl/.pal palette.",
            ),
            ParamSpec(
                name="palette_path",
                label="Lospec Palette File",
                param_type=ParamType.PATH,
                default="",
                description="Local .hex, .gpl, or .pal palette file (drag & drop supported).",
            ),
            ParamSpec(
                name="color_levels",
                label="Color Levels",
                param_type=ParamType.INT,
                default=6,
                min_value=2,
                max_value=32,
                step=1,
                description="Channel quantization steps for Uniform RGB and Grayscale modes.",
            ),
            ParamSpec(
                name="contrast",
                label="Contrast",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.2,
                max_value=3.0,
                step=0.05,
                description="Pre-quantization tonal contrast.",
            ),
            ParamSpec(
                name="brightness",
                label="Brightness",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-0.5,
                max_value=0.5,
                step=0.01,
                description="Pre-quantization brightness offset.",
            ),
        ),
    ),
    "halftone": LayerTypeSpec(
        type_id="halftone",
        display_name="Halftone (Noktalama)",
        category=LayerCategory.FILTER,
        shader_file="halftone.frag",
        params=(
            ParamSpec(
                name="dot_density",
                label="Dot Density",
                param_type=ParamType.FLOAT,
                default=48.0,
                min_value=8.0,
                max_value=200.0,
                step=1.0,
                description="Halftone screen frequency across the canvas.",
            ),
            ParamSpec(
                name="angle",
                label="Screen Angle (°)",
                param_type=ParamType.FLOAT,
                default=45.0,
                min_value=0.0,
                max_value=90.0,
                step=1.0,
                description="Print halftone screen rotation angle in degrees.",
            ),
            ParamSpec(
                name="pattern",
                label="Pattern",
                param_type=ParamType.ENUM,
                default=0,
                choices=("Circle Dots", "Diamond", "Line Screen", "Crosshatch"),
                description="Halftone dot geometry.",
            ),
            ParamSpec(
                name="softness",
                label="Edge Softness",
                param_type=ParamType.FLOAT,
                default=0.08,
                min_value=0.01,
                max_value=0.5,
                step=0.01,
                description="Anti-aliasing / ink bleed feather at dot edges.",
            ),
            ParamSpec(
                name="contrast",
                label="Contrast",
                param_type=ParamType.FLOAT,
                default=1.15,
                min_value=0.2,
                max_value=3.0,
                step=0.05,
                description="Input tone contrast before dot sizing.",
            ),
            ParamSpec(
                name="invert",
                label="Invert Dots",
                param_type=ParamType.BOOL,
                default=False,
                description="Invert ink coverage (bright tones become larger dots).",
            ),
            ParamSpec(
                name="color_mode",
                label="Output Mode",
                param_type=ParamType.ENUM,
                default=0,
                choices=("Ink on Paper", "Source Color Dots", "Alpha Cutout (Transparent BG)"),
                description="Opaque print poster or transparent alpha overlay cutout.",
            ),
            ParamSpec(
                name="ink_color",
                label="Ink Color",
                param_type=ParamType.COLOR,
                default=(0.918, 0.345, 0.047),  # MKC Burnt Orange #EA580C
                description="Halftone ink color.",
            ),
            ParamSpec(
                name="paper_color",
                label="Paper Color",
                param_type=ParamType.COLOR,
                default=(0.031, 0.035, 0.051),  # MKC Space Black #08090D
                description="Background paper color (unused in Alpha Cutout mode).",
            ),
        ),
    ),
    "film_grain": LayerTypeSpec(
        type_id="film_grain",
        display_name="Film Grain",
        category=LayerCategory.FILTER,
        shader_file="film_grain.frag",
        params=(
            ParamSpec(
                name="intensity",
                label="Grain Intensity",
                param_type=ParamType.FLOAT,
                default=0.28,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Analog film grain amplitude.",
            ),
            ParamSpec(
                name="grain_size",
                label="Grain Size (px)",
                param_type=ParamType.FLOAT,
                default=1.5,
                min_value=1.0,
                max_value=6.0,
                step=0.1,
                description="Silver-halide grain clump size in pixels.",
            ),
            ParamSpec(
                name="color_grain",
                label="Chroma Grain",
                param_type=ParamType.FLOAT,
                default=0.25,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="0 = monochrome B&W grain, 1 = full RGB dye-cloud chroma grain.",
            ),
            ParamSpec(
                name="midtone_weight",
                label="Midtone Response",
                param_type=ParamType.FLOAT,
                default=0.65,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Concentrates photographic grain in midtones like real film stock.",
            ),
            ParamSpec(
                name="contrast",
                label="Base Contrast",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.5,
                max_value=2.0,
                step=0.05,
                description="Pre-grain tonal contrast adjustment.",
            ),
        ),
    ),
    "alpha_overlay": LayerTypeSpec(
        type_id="alpha_overlay",
        display_name="Alpha Grunge / Overlay",
        category=LayerCategory.FILTER,
        shader_file="alpha_overlay.frag",
        params=(
            ParamSpec(
                name="threshold",
                label="Mask Threshold",
                param_type=ParamType.FLOAT,
                default=0.45,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                description="Luminance threshold converting surface texture into transparent alpha.",
            ),
            ParamSpec(
                name="softness",
                label="Edge Softness",
                param_type=ParamType.FLOAT,
                default=0.16,
                min_value=0.0,
                max_value=0.5,
                step=0.01,
                description="Alpha feather transition width around threshold.",
            ),
            ParamSpec(
                name="invert_mask",
                label="Invert Alpha Mask",
                param_type=ParamType.BOOL,
                default=False,
                description="Use dark crevices/cracks as opaque ink and bright areas as transparent.",
            ),
            ParamSpec(
                name="alpha_strength",
                label="Alpha Strength",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Overall opacity multiplier for the generated alpha mask.",
            ),
            ParamSpec(
                name="use_source_color",
                label="Keep Source RGB",
                param_type=ParamType.BOOL,
                default=False,
                description="Keep input RGB colors instead of applying solid tint color.",
            ),
            ParamSpec(
                name="tint_color",
                label="Overlay Tint",
                param_type=ParamType.COLOR,
                default=(0.945, 0.929, 0.902),  # MKC Mellow White #F1EDE6
                description="Color applied to visible overlay pixels when Keep Source RGB is off.",
            ),
        ),
    ),
    "color_ramp": LayerTypeSpec(
        type_id="color_ramp",
        display_name="Color Ramp (Gradient Map)",
        category=LayerCategory.FILTER,
        shader_file="color_ramp.frag",
        params=(
            ParamSpec(
                name="palette_preset",
                label="Palette Preset",
                param_type=ParamType.ENUM,
                default=0,
                choices=(
                    "MKC Ember",
                    "Rusted Metal",
                    "Mossy Pixel Grass",
                    "Worn Poster Paper",
                    "Cold Basalt",
                    "Desert Sandstone",
                    "Custom (.hex/.gpl/.pal)",
                ),
                description="Built-in ramp or imported Lospec palette file.",
            ),
            ParamSpec(
                name="palette_path",
                label="Lospec Palette File",
                param_type=ParamType.PATH,
                default="",
                description="Local .hex, .gpl, or .pal palette file (drag & drop supported).",
            ),
            ParamSpec(
                name="interpolation",
                label="Interpolation",
                param_type=ParamType.ENUM,
                default=0,
                choices=("Smooth Gradient", "Stepped Bands"),
                description="Smooth gradient ramp or hard discrete palette bands.",
            ),
            ParamSpec(
                name="reverse",
                label="Reverse Palette",
                param_type=ParamType.BOOL,
                default=False,
                description="Flip low-to-high palette color ordering.",
            ),
            ParamSpec(
                name="range_min",
                label="Range Min",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                description="Input luminance mapped to first palette color.",
            ),
            ParamSpec(
                name="range_max",
                label="Range Max",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                description="Input luminance mapped to last palette color.",
            ),
            ParamSpec(
                name="preserve_alpha",
                label="Preserve Alpha",
                param_type=ParamType.BOOL,
                default=True,
                description="Retain upstream transparency when remapping colors.",
            ),
        ),
    ),
    "svg_mask": LayerTypeSpec(
        type_id="svg_mask",
        display_name="SVG Mask / Badge / Decal",
        category=LayerCategory.GENERATOR,
        shader_file="svg_mask.frag",
        params=(
            ParamSpec(
                name="svg_path",
                label="SVG File (.svg)",
                param_type=ParamType.PATH,
                default="",
                description="Local .svg vector file rasterized into high-res mask/height/decal.",
            ),
            ParamSpec(
                name="output_mode",
                label="Output Mode",
                param_type=ParamType.ENUM,
                default=1,  # Embossed Badge (Height)
                choices=("Crisp Mask", "Embossed Badge (Height)", "Worn Decal (Alpha)"),
                description="Mask, bevelled relief height map (for Normal/PBR), or worn transparent decal.",
            ),
            ParamSpec(
                name="scale",
                label="Scale",
                param_type=ParamType.FLOAT,
                default=0.85,
                min_value=0.2,
                max_value=4.0,
                step=0.02,
                description="Vector scale inside canvas.",
            ),
            ParamSpec(
                name="rotation",
                label="Rotation (°)",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-180.0,
                max_value=180.0,
                step=1.0,
                description="Rotation angle in degrees.",
            ),
            ParamSpec(
                name="offset_x",
                label="Offset X",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Horizontal offset.",
            ),
            ParamSpec(
                name="offset_y",
                label="Offset Y",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Vertical offset.",
            ),
            ParamSpec(
                name="tile_repeat",
                label="Tile Repeat",
                param_type=ParamType.BOOL,
                default=False,
                description="Repeat SVG shape seamlessly across canvas.",
            ),
            ParamSpec(
                name="bevel_width",
                label="Bevel Width (px)",
                param_type=ParamType.INT,
                default=14,
                min_value=2,
                max_value=48,
                step=1,
                description="Gaussian bevel width for Embossed Badge height slopes & edge wear.",
            ),
            ParamSpec(
                name="bevel_curve",
                label="Bevel Profile",
                param_type=ParamType.FLOAT,
                default=0.85,
                min_value=0.25,
                max_value=3.0,
                step=0.05,
                description="Exponent shaping round (<1) vs sharp chamfered (>1) badge edges.",
            ),
            ParamSpec(
                name="emboss_height",
                label="Emboss Height",
                param_type=ParamType.FLOAT,
                default=0.95,
                min_value=0.1,
                max_value=1.0,
                step=0.02,
                description="Peak height of the embossed vector relief.",
            ),
            ParamSpec(
                name="wear_amount",
                label="Edge Wear / Chipping",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Procedural edge erosion & chipping for distressed badges and decals.",
            ),
            ParamSpec(
                name="wear_scale",
                label="Wear Detail Scale",
                param_type=ParamType.FLOAT,
                default=14.0,
                min_value=2.0,
                max_value=48.0,
                step=1.0,
                description="Frequency of edge chipping noise.",
            ),
            ParamSpec(
                name="decal_color",
                label="Decal Color",
                param_type=ParamType.COLOR,
                default=(0.918, 0.345, 0.047),  # MKC Burnt Orange #EA580C
                description="RGB tint applied in Worn Decal mode.",
            ),
            ParamSpec(
                name="invert",
                label="Invert Mask",
                param_type=ParamType.BOOL,
                default=False,
                description="Invert SVG foreground/background silhouette.",
            ),
        ),
    ),
    "brick_grid": LayerTypeSpec(
        type_id="brick_grid",
        display_name="Brick / Grid / Hex",
        category=LayerCategory.GENERATOR,
        shader_file="brick_grid.frag",
        params=(
            ParamSpec(
                name="pattern",
                label="Pattern Mode",
                param_type=ParamType.ENUM,
                default=0,
                choices=("Brick / Running Bond", "Grid / Tile", "Herringbone", "Hex"),
                description="Toroidal seamless geometric pattern mode.",
            ),
            ParamSpec(
                name="rows",
                label="Rows",
                param_type=ParamType.INT,
                default=6,
                min_value=1,
                max_value=32,
                step=1,
                description="Vertical pattern cell repetitions (integer toroidal period).",
            ),
            ParamSpec(
                name="cols",
                label="Columns",
                param_type=ParamType.INT,
                default=4,
                min_value=1,
                max_value=32,
                step=1,
                description="Horizontal pattern cell repetitions (integer toroidal period).",
            ),
            ParamSpec(
                name="mortar_width",
                label="Mortar Width",
                param_type=ParamType.FLOAT,
                default=0.06,
                min_value=0.0,
                max_value=0.4,
                step=0.005,
                description="Gap thickness between bricks or tiles.",
            ),
            ParamSpec(
                name="bevel",
                label="Mortar Bevel",
                param_type=ParamType.FLOAT,
                default=0.08,
                min_value=0.0,
                max_value=0.4,
                step=0.005,
                description="Smooth edge slope from mortar groove up to tile surface.",
            ),
            ParamSpec(
                name="row_offset",
                label="Row Offset",
                param_type=ParamType.FLOAT,
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                description="Horizontal stagger per row in Brick / Running Bond mode.",
            ),
            ParamSpec(
                name="height_variation",
                label="Height Variation",
                param_type=ParamType.FLOAT,
                default=0.25,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Per-brick random luminance/height variation seeded by layer seed.",
            ),
            ParamSpec(
                name="edge_wear",
                label="Edge Wear",
                param_type=ParamType.FLOAT,
                default=0.15,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="Toroidal seamless procedural chipping and mortar edge weathering.",
            ),
        ),
    ),
    "levels": LayerTypeSpec(
        type_id="levels",
        display_name="Levels / Contrast",
        category=LayerCategory.FILTER,
        shader_file="levels.frag",
        params=(
            ParamSpec(
                name="in_black",
                label="Input Black",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=0.99,
                step=0.01,
                description="Input black point remapped to 0.0.",
            ),
            ParamSpec(
                name="in_white",
                label="Input White",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.01,
                max_value=1.0,
                step=0.01,
                description="Input white point remapped to 1.0.",
            ),
            ParamSpec(
                name="gamma",
                label="Gamma (Midtones)",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.1,
                max_value=5.0,
                step=0.02,
                description="Midtone power curve (>1 brightens, <1 darkens).",
            ),
            ParamSpec(
                name="out_black",
                label="Output Black",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                description="Output floor level.",
            ),
            ParamSpec(
                name="out_white",
                label="Output White",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                description="Output ceiling level.",
            ),
            ParamSpec(
                name="invert",
                label="Invert",
                param_type=ParamType.BOOL,
                default=False,
                description="Invert luminance/color values.",
            ),
            ParamSpec(
                name="clamp",
                label="Clamp [0, 1]",
                param_type=ParamType.BOOL,
                default=True,
                description="Clamp output to [0, 1] (disable to preserve RGBA32F HDR headroom).",
            ),
        ),
    ),
    "warp_distort": LayerTypeSpec(
        type_id="warp_distort",
        display_name="Warp / Distort",
        category=LayerCategory.FILTER,
        shader_file="warp_distort.frag",
        params=(
            ParamSpec(
                name="intensity",
                label="Warp Intensity",
                param_type=ParamType.FLOAT,
                default=0.08,
                min_value=0.0,
                max_value=0.5,
                step=0.005,
                description="Domain warping displacement strength.",
            ),
            ParamSpec(
                name="scale",
                label="Noise Scale",
                param_type=ParamType.FLOAT,
                default=4.0,
                min_value=1.0,
                max_value=32.0,
                step=0.5,
                description="Periodic frequency of warp field (integer-snapped for seamless tiling).",
            ),
            ParamSpec(
                name="octaves",
                label="Octaves",
                param_type=ParamType.INT,
                default=4,
                min_value=1,
                max_value=8,
                step=1,
                description="Fractal detail octaves in the domain warp field.",
            ),
            ParamSpec(
                name="angle",
                label="Flow Angle (°)",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-180.0,
                max_value=180.0,
                step=1.0,
                description="Directional orientation of anisotropic warp flow.",
            ),
            ParamSpec(
                name="anisotropy",
                label="Anisotropy",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                description="0 = isotropic organic swirl; 1 = directional wood/marble grain shear.",
            ),
            ParamSpec(
                name="anim_speed",
                label="Loop Speed (u_time)",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=8.0,
                step=1.0,
                description="Seamless animation cycles per u_time loop (0 = static).",
            ),
        ),
    ),
    "transform": LayerTypeSpec(
        type_id="transform",
        display_name="Transform (Tile / Rotate)",
        category=LayerCategory.FILTER,
        shader_file="transform.frag",
        params=(
            ParamSpec(
                name="scale_x",
                label="Scale X",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.125,
                max_value=4.0,
                step=0.05,
                description="Horizontal pattern scale.",
            ),
            ParamSpec(
                name="scale_y",
                label="Scale Y",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.125,
                max_value=4.0,
                step=0.05,
                description="Vertical pattern scale.",
            ),
            ParamSpec(
                name="rotation",
                label="Rotation (°)",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-180.0,
                max_value=180.0,
                step=1.0,
                description="Pattern rotation angle in degrees.",
            ),
            ParamSpec(
                name="offset_x",
                label="Offset X",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Toroidal horizontal UV offset.",
            ),
            ParamSpec(
                name="offset_y",
                label="Offset Y",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=-1.0,
                max_value=1.0,
                step=0.01,
                description="Toroidal vertical UV offset.",
            ),
            ParamSpec(
                name="tile_repeat",
                label="Tile Repeat",
                param_type=ParamType.INT,
                default=1,
                min_value=1,
                max_value=16,
                step=1,
                description="Integer toroidal tiling repetition count.",
            ),
        ),
    ),
    "custom_glsl": LayerTypeSpec(
        type_id="custom_glsl",
        display_name="Custom GLSL Shader (.frag)",
        category=LayerCategory.GENERATOR,
        shader_file="",
        params=(
            ParamSpec(
                name="shader_path",
                label="GLSL Shader (.frag)",
                param_type=ParamType.PATH,
                default="",
                description="External GLSL 330 .frag file; auto-detects uniforms & live compiles.",
            ),
        ),
    ),
}


def get_layer_spec(type_id: str) -> LayerTypeSpec:
    """Look up a registered LayerTypeSpec by type_id."""
    if type_id not in LAYER_REGISTRY:
        raise KeyError(
            f"Unknown layer type '{type_id}'. Available: {sorted(LAYER_REGISTRY.keys())}"
        )
    return LAYER_REGISTRY[type_id]
