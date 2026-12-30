"""Channel Packer data structures, industry presets (ORM, Unity, HDRP), and float32 packing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from core.pbr import PBRChannel


class ChannelSource(str, Enum):
    ALBEDO_R = "albedo_r"
    ALBEDO_G = "albedo_g"
    ALBEDO_B = "albedo_b"
    ALBEDO_A = "albedo_a"
    HEIGHT = "height"
    NORMAL_X = "normal_x"
    NORMAL_Y = "normal_y"
    NORMAL_Z = "normal_z"
    ROUGHNESS = "roughness"
    SMOOTHNESS = "smoothness"
    AO = "ao"
    METALLIC = "metallic"
    COMPOSITE_R = "composite_r"
    COMPOSITE_G = "composite_g"
    COMPOSITE_B = "composite_b"
    ALPHA = "alpha"
    ZERO = "zero"
    ONE = "one"

    @property
    def label(self) -> str:
        return _SOURCE_LABELS[self]

    @property
    def required_pbr_channel(self) -> PBRChannel | None:
        return _SOURCE_REQUIRED_MAP[self]


_SOURCE_LABELS: dict[ChannelSource, str] = {
    ChannelSource.ALBEDO_R: "Albedo R",
    ChannelSource.ALBEDO_G: "Albedo G",
    ChannelSource.ALBEDO_B: "Albedo B",
    ChannelSource.ALBEDO_A: "Albedo A",
    ChannelSource.HEIGHT: "Height (Luma)",
    ChannelSource.NORMAL_X: "Normal X (R)",
    ChannelSource.NORMAL_Y: "Normal Y (G)",
    ChannelSource.NORMAL_Z: "Normal Z (B)",
    ChannelSource.ROUGHNESS: "Roughness",
    ChannelSource.SMOOTHNESS: "Smoothness (1 - Rough)",
    ChannelSource.AO: "Ambient Occlusion",
    ChannelSource.METALLIC: "Metallic",
    ChannelSource.COMPOSITE_R: "Composite R",
    ChannelSource.COMPOSITE_G: "Composite G",
    ChannelSource.COMPOSITE_B: "Composite B",
    ChannelSource.ALPHA: "Composite Alpha",
    ChannelSource.ZERO: "Constant 0.0 (Black)",
    ChannelSource.ONE: "Constant 1.0 (White)",
}

_SOURCE_REQUIRED_MAP: dict[ChannelSource, PBRChannel | None] = {
    ChannelSource.ALBEDO_R: PBRChannel.ALBEDO,
    ChannelSource.ALBEDO_G: PBRChannel.ALBEDO,
    ChannelSource.ALBEDO_B: PBRChannel.ALBEDO,
    ChannelSource.ALBEDO_A: PBRChannel.ALBEDO,
    ChannelSource.HEIGHT: PBRChannel.COMPOSITE,
    ChannelSource.NORMAL_X: PBRChannel.NORMAL,
    ChannelSource.NORMAL_Y: PBRChannel.NORMAL,
    ChannelSource.NORMAL_Z: PBRChannel.NORMAL,
    ChannelSource.ROUGHNESS: PBRChannel.ROUGHNESS,
    ChannelSource.SMOOTHNESS: PBRChannel.ROUGHNESS,
    ChannelSource.AO: PBRChannel.AO,
    ChannelSource.METALLIC: PBRChannel.METALLIC,
    ChannelSource.COMPOSITE_R: PBRChannel.COMPOSITE,
    ChannelSource.COMPOSITE_G: PBRChannel.COMPOSITE,
    ChannelSource.COMPOSITE_B: PBRChannel.COMPOSITE,
    ChannelSource.ALPHA: PBRChannel.COMPOSITE,
    ChannelSource.ZERO: None,
    ChannelSource.ONE: None,
}


@dataclass(frozen=True)
class ChannelSlot:
    """Single output color channel mapping with optional inversion."""

    source: ChannelSource
    invert: bool = False

    def summary(self) -> str:
        prefix = "1-" if self.invert else ""
        return f"{prefix}{self.source.label}"


@dataclass(frozen=True)
class PackedMapSpec:
    """Definition of one exported texture file and its R/G/B/(A) or grayscale channels."""

    suffix: str
    display_name: str
    channels: tuple[ChannelSlot, ...]  # 1 (grayscale), 3 (RGB), or 4 (RGBA)
    description: str = ""

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    def required_pbr_channels(self) -> set[PBRChannel]:
        needed: set[PBRChannel] = set()
        for slot in self.channels:
            req = slot.source.required_pbr_channel
            if req is not None:
                needed.add(req)
        return needed

    def channel_mapping_summary(self) -> str:
        if len(self.channels) == 1:
            return f"L: {self.channels[0].summary()}"
        names = ("R", "G", "B", "A")
        parts = [f"{names[i]}:{slot.summary()}" for i, slot in enumerate(self.channels)]
        return " | ".join(parts)


@dataclass(frozen=True)
class ChannelPackPreset:
    """Preconfigured set of packed output maps targeting a game engine or design workflow."""

    preset_id: str
    name: str
    description: str
    maps: tuple[PackedMapSpec, ...]
    normal_flip_y: bool | None = None  # True: DirectX -Y, False: OpenGL +Y, None: keep project


PACKER_PRESETS: dict[str, ChannelPackPreset] = {
    "unreal_orm": ChannelPackPreset(
        preset_id="unreal_orm",
        name="Unreal Engine / glTF (ORM)",
        description="Albedo, DirectX Normal (-Y), paketlenmiş ORM (R:AO, G:Roughness, B:Metallic) ve Height.",
        normal_flip_y=True,
        maps=(
            PackedMapSpec(
                suffix="_Albedo",
                display_name="Albedo",
                channels=(
                    ChannelSlot(ChannelSource.ALBEDO_R),
                    ChannelSlot(ChannelSource.ALBEDO_G),
                    ChannelSlot(ChannelSource.ALBEDO_B),
                ),
                description="Base Color (RGB)",
            ),
            PackedMapSpec(
                suffix="_Normal",
                display_name="Normal (DirectX -Y)",
                channels=(
                    ChannelSlot(ChannelSource.NORMAL_X),
                    ChannelSlot(ChannelSource.NORMAL_Y),
                    ChannelSlot(ChannelSource.NORMAL_Z),
                ),
                description="Tangent-space Normal Map",
            ),
            PackedMapSpec(
                suffix="_ORM",
                display_name="ORM (AO / Rough / Metal)",
                channels=(
                    ChannelSlot(ChannelSource.AO),
                    ChannelSlot(ChannelSource.ROUGHNESS),
                    ChannelSlot(ChannelSource.METALLIC),
                ),
                description="R: Ambient Occlusion, G: Roughness, B: Metallic",
            ),
            PackedMapSpec(
                suffix="_Height",
                display_name="Height (Displacement)",
                channels=(ChannelSlot(ChannelSource.HEIGHT),),
                description="Single-channel heightfield (ideal for 16-bit PNG/TIFF)",
            ),
        ),
    ),
    "unity_standard": ChannelPackPreset(
        preset_id="unity_standard",
        name="Unity Standard / URP (Metallic+Smoothness)",
        description="Albedo, OpenGL Normal (+Y), MetallicSmoothness (R:Metallic, A:Smoothness), AO ve Height.",
        normal_flip_y=False,
        maps=(
            PackedMapSpec(
                suffix="_Albedo",
                display_name="Albedo",
                channels=(
                    ChannelSlot(ChannelSource.ALBEDO_R),
                    ChannelSlot(ChannelSource.ALBEDO_G),
                    ChannelSlot(ChannelSource.ALBEDO_B),
                    ChannelSlot(ChannelSource.ALPHA),
                ),
                description="Base Color + Alpha (RGBA)",
            ),
            PackedMapSpec(
                suffix="_Normal",
                display_name="Normal (OpenGL +Y)",
                channels=(
                    ChannelSlot(ChannelSource.NORMAL_X),
                    ChannelSlot(ChannelSource.NORMAL_Y),
                    ChannelSlot(ChannelSource.NORMAL_Z),
                ),
                description="Tangent-space Normal Map (OpenGL +Y)",
            ),
            PackedMapSpec(
                suffix="_MetallicSmoothness",
                display_name="Metallic / Smoothness",
                channels=(
                    ChannelSlot(ChannelSource.METALLIC),
                    ChannelSlot(ChannelSource.ZERO),
                    ChannelSlot(ChannelSource.ZERO),
                    ChannelSlot(ChannelSource.SMOOTHNESS),
                ),
                description="R: Metallic, A: Smoothness (1 - Roughness)",
            ),
            PackedMapSpec(
                suffix="_AO",
                display_name="Ambient Occlusion",
                channels=(ChannelSlot(ChannelSource.AO),),
                description="Single-channel AO",
            ),
            PackedMapSpec(
                suffix="_Height",
                display_name="Height",
                channels=(ChannelSlot(ChannelSource.HEIGHT),),
                description="Single-channel heightfield",
            ),
        ),
    ),
    "unity_hdrp": ChannelPackPreset(
        preset_id="unity_hdrp",
        name="Unity HDRP (Mask Map)",
        description="BaseMap, OpenGL Normal (+Y) ve HDRP MaskMap (R:Metallic, G:AO, B:Height, A:Smoothness).",
        normal_flip_y=False,
        maps=(
            PackedMapSpec(
                suffix="_BaseMap",
                display_name="BaseMap",
                channels=(
                    ChannelSlot(ChannelSource.ALBEDO_R),
                    ChannelSlot(ChannelSource.ALBEDO_G),
                    ChannelSlot(ChannelSource.ALBEDO_B),
                    ChannelSlot(ChannelSource.ALPHA),
                ),
                description="HDRP Base Color (RGBA)",
            ),
            PackedMapSpec(
                suffix="_Normal",
                display_name="Normal (OpenGL +Y)",
                channels=(
                    ChannelSlot(ChannelSource.NORMAL_X),
                    ChannelSlot(ChannelSource.NORMAL_Y),
                    ChannelSlot(ChannelSource.NORMAL_Z),
                ),
                description="HDRP OpenGL Normal Map",
            ),
            PackedMapSpec(
                suffix="_MaskMap",
                display_name="HDRP MaskMap (MODS)",
                channels=(
                    ChannelSlot(ChannelSource.METALLIC),
                    ChannelSlot(ChannelSource.AO),
                    ChannelSlot(ChannelSource.HEIGHT),
                    ChannelSlot(ChannelSource.SMOOTHNESS),
                ),
                description="R: Metallic, G: AO, B: Detail/Height, A: Smoothness",
            ),
        ),
    ),
    "pbr_separate": ChannelPackPreset(
        preset_id="pbr_separate",
        name="Standart Ayrı PBR (Blender / Godot)",
        description="Tüm PBR haritalarını ayrı dosyalar halinde dışa aktarır (OpenGL +Y Normal).",
        normal_flip_y=False,
        maps=(
            PackedMapSpec(
                suffix="_Albedo",
                display_name="Albedo",
                channels=(
                    ChannelSlot(ChannelSource.ALBEDO_R),
                    ChannelSlot(ChannelSource.ALBEDO_G),
                    ChannelSlot(ChannelSource.ALBEDO_B),
                ),
            ),
            PackedMapSpec(
                suffix="_Normal",
                display_name="Normal",
                channels=(
                    ChannelSlot(ChannelSource.NORMAL_X),
                    ChannelSlot(ChannelSource.NORMAL_Y),
                    ChannelSlot(ChannelSource.NORMAL_Z),
                ),
            ),
            PackedMapSpec(
                suffix="_Roughness",
                display_name="Roughness",
                channels=(ChannelSlot(ChannelSource.ROUGHNESS),),
            ),
            PackedMapSpec(
                suffix="_Metallic",
                display_name="Metallic",
                channels=(ChannelSlot(ChannelSource.METALLIC),),
            ),
            PackedMapSpec(
                suffix="_AO",
                display_name="Ambient Occlusion",
                channels=(ChannelSlot(ChannelSource.AO),),
            ),
            PackedMapSpec(
                suffix="_Height",
                display_name="Height",
                channels=(ChannelSlot(ChannelSource.HEIGHT),),
            ),
        ),
    ),
    "graphic_overlay": ChannelPackPreset(
        preset_id="graphic_overlay",
        name="Grafik Tasarım / Afiş (Alpha Overlay RGBA)",
        description="Şeffaf arka planlı Grunge, Halftone veya Film Grain katman çıktısını 2K/4K RGBA olarak dışa aktarır.",
        normal_flip_y=None,
        maps=(
            PackedMapSpec(
                suffix="_Overlay",
                display_name="Composite RGBA (Alpha)",
                channels=(
                    ChannelSlot(ChannelSource.COMPOSITE_R),
                    ChannelSlot(ChannelSource.COMPOSITE_G),
                    ChannelSlot(ChannelSource.COMPOSITE_B),
                    ChannelSlot(ChannelSource.ALPHA),
                ),
                description="Full RGBA preserving transparent Alpha Grunge / Halftone cutouts",
            ),
        ),
    ),
    "pixel_art_sprite": ChannelPackPreset(
        preset_id="pixel_art_sprite",
        name="Pixel Art (Kilitli Çözünürlük RGBA)",
        description="16×16..128×128 kilitli Pixel Art dokusunu keskin Nearest-Neighbor RGBA olarak dışa aktarır.",
        normal_flip_y=None,
        maps=(
            PackedMapSpec(
                suffix="_PixelArt",
                display_name="Pixel Art RGBA",
                channels=(
                    ChannelSlot(ChannelSource.COMPOSITE_R),
                    ChannelSlot(ChannelSource.COMPOSITE_G),
                    ChannelSlot(ChannelSource.COMPOSITE_B),
                    ChannelSlot(ChannelSource.ALPHA),
                ),
                description="Crisp quantized & Bayer-dithered Pixel Art tile",
            ),
        ),
    ),
    "custom_packed": ChannelPackPreset(
        preset_id="custom_packed",
        name="Özel Kanal Paketleme (Custom R/G/B/A)",
        description="R, G, B ve isteğe bağlı A kanallarına istediğiniz haritaları kendiniz atayın.",
        normal_flip_y=None,
        maps=(
            PackedMapSpec(
                suffix="_Packed",
                display_name="Custom Packed Map",
                channels=(
                    ChannelSlot(ChannelSource.AO),
                    ChannelSlot(ChannelSource.ROUGHNESS),
                    ChannelSlot(ChannelSource.METALLIC),
                    ChannelSlot(ChannelSource.HEIGHT),
                ),
                description="User-defined channel packing",
            ),
        ),
    ),
}


def extract_channel(
    maps_np: dict[PBRChannel, np.ndarray],
    slot: ChannelSlot,
    shape_hw: tuple[int, int],
) -> np.ndarray:
    """Extract a single (H, W) float32 channel in [0, 1] for a ChannelSlot."""
    h, w = shape_hw
    src = slot.source

    if src == ChannelSource.ZERO:
        ch = np.zeros((h, w), dtype=np.float32)
    elif src == ChannelSource.ONE:
        ch = np.ones((h, w), dtype=np.float32)
    elif src == ChannelSource.ALBEDO_R:
        ch = maps_np[PBRChannel.ALBEDO][..., 0]
    elif src == ChannelSource.ALBEDO_G:
        ch = maps_np[PBRChannel.ALBEDO][..., 1]
    elif src == ChannelSource.ALBEDO_B:
        ch = maps_np[PBRChannel.ALBEDO][..., 2]
    elif src == ChannelSource.ALBEDO_A:
        ch = maps_np[PBRChannel.ALBEDO][..., 3]
    elif src == ChannelSource.COMPOSITE_R:
        ch = maps_np[PBRChannel.COMPOSITE][..., 0]
    elif src == ChannelSource.COMPOSITE_G:
        ch = maps_np[PBRChannel.COMPOSITE][..., 1]
    elif src == ChannelSource.COMPOSITE_B:
        ch = maps_np[PBRChannel.COMPOSITE][..., 2]
    elif src == ChannelSource.ALPHA:
        ch = maps_np[PBRChannel.COMPOSITE][..., 3]
    elif src == ChannelSource.HEIGHT:
        comp = maps_np[PBRChannel.COMPOSITE]
        ch = comp[..., 0] * 0.299 + comp[..., 1] * 0.587 + comp[..., 2] * 0.114
    elif src == ChannelSource.NORMAL_X:
        ch = maps_np[PBRChannel.NORMAL][..., 0]
    elif src == ChannelSource.NORMAL_Y:
        ch = maps_np[PBRChannel.NORMAL][..., 1]
    elif src == ChannelSource.NORMAL_Z:
        ch = maps_np[PBRChannel.NORMAL][..., 2]
    elif src == ChannelSource.ROUGHNESS:
        ch = maps_np[PBRChannel.ROUGHNESS][..., 0]
    elif src == ChannelSource.SMOOTHNESS:
        ch = 1.0 - np.clip(maps_np[PBRChannel.ROUGHNESS][..., 0], 0.0, 1.0)
    elif src == ChannelSource.AO:
        ch = maps_np[PBRChannel.AO][..., 0]
    elif src == ChannelSource.METALLIC:
        ch = maps_np[PBRChannel.METALLIC][..., 0]
    else:
        raise ValueError(f"Unsupported ChannelSource: {src}")

    ch = np.clip(np.asarray(ch, dtype=np.float32), 0.0, 1.0)
    if slot.invert:
        ch = 1.0 - ch
    return ch


def pack_map(
    maps_np: dict[PBRChannel, np.ndarray],
    spec: PackedMapSpec,
    shape_hw: tuple[int, int],
) -> np.ndarray:
    """Assemble a (H, W) grayscale or (H, W, 3/4) RGB/RGBA float32 array for a PackedMapSpec."""
    if len(spec.channels) == 1:
        return extract_channel(maps_np, spec.channels[0], shape_hw)
    planes = [extract_channel(maps_np, slot, shape_hw) for slot in spec.channels]
    return np.stack(planes, axis=-1).astype(np.float32)
