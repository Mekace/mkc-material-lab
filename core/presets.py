"""Built-in and User Custom Material Preset Library for MKC's Material Lab.

Presets store strictly non-destructive procedural graphs (layers, seeds,
resolution, PBR settings) — zero pixel data.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from core.engine import ComputeEngine
from core.layer import Layer, LayerStack
from core.pbr import PBRSettings
from core.project import APP_ID, ProjectDocument
from core.schema import BlendMode


DEFAULT_USER_PRESETS_DIR = Path.home() / ".config" / "mkc-material-lab" / "presets"


@dataclass(frozen=True)
class MaterialPreset:
    """Reusable non-destructive material template with category and metadata."""

    preset_id: str
    name: str
    category: str  # "3D PBR", "Pixel Art", "Afiş / 2D", "Özel"
    description: str
    resolution: tuple[int, int]
    layers: tuple[dict[str, Any], ...]
    pbr: dict[str, Any]
    is_builtin: bool = True
    file_path: Path | None = None

    def to_document(self) -> ProjectDocument:
        """Instantiate a fresh ProjectDocument from this preset."""
        stack = LayerStack.from_dict(
            {
                "resolution": [self.resolution[0], self.resolution[1]],
                "layers": [dict(item) for item in self.layers],
            }
        )
        return ProjectDocument(
            name=self.name,
            stack=stack,
            metadata={"pbr": dict(self.pbr)},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "app": APP_ID,
            "preset_id": self.preset_id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "resolution": [self.resolution[0], self.resolution[1]],
            "layers": [dict(item) for item in self.layers],
            "pbr": dict(self.pbr),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        is_builtin: bool = False,
        file_path: Path | None = None,
    ) -> MaterialPreset:
        res = data.get("resolution", [512, 512])
        return cls(
            preset_id=str(data.get("preset_id") or (file_path.stem if file_path else "custom")),
            name=str(data.get("name") or "Adsız Şablon"),
            category=str(data.get("category") or "Özel"),
            description=str(data.get("description") or ""),
            resolution=(int(res[0]), int(res[1])),
            layers=tuple(data.get("layers", [])),
            pbr=dict(data.get("pbr", PBRSettings().to_dict())),
            is_builtin=is_builtin,
            file_path=file_path,
        )


def _layer_dict(layer: Layer) -> dict[str, Any]:
    d = layer.to_dict()
    d.pop("id", None)
    return d


def _build_builtin_presets() -> tuple[MaterialPreset, ...]:
    return (
        MaterialPreset(
            preset_id="rusted_metal",
            name="Paslı Metal",
            category="3D PBR",
            description="Korozyonlu çukur desenli metalik yüzey (PBR Metallic + Roughness + Normal).",
            resolution=(512, 512),
            layers=(
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Metal Base",
                        seed=108,
                        params={"scale": 5.0, "octaves": 6, "persistence": 0.58, "contrast": 1.25},
                    )
                ),
                _layer_dict(
                    Layer(
                        "voronoi",
                        name="Pitted Rust",
                        seed=214,
                        blend_mode=BlendMode.MULTIPLY,
                        opacity=0.65,
                        params={"scale": 10.0, "jitter": 0.95, "mode": 2, "contrast": 1.4},
                    )
                ),
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Oxide Flecks",
                        seed=319,
                        blend_mode=BlendMode.OVERLAY,
                        opacity=0.55,
                        params={"scale": 20.0, "octaves": 4, "ridge": True},
                    )
                ),
                _layer_dict(
                    Layer(
                        "color_ramp",
                        name="Rust Gradient",
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        params={"palette_preset": 1, "interpolation": 0},  # Rusted Metal
                    )
                ),
            ),
            pbr=PBRSettings(
                normal_strength=4.5,
                normal_kernel=1,
                roughness_base=0.62,
                roughness_contrast=1.35,
                roughness_invert=True,
                metallic=0.72,
                ao_radius=12.0,
                ao_strength=1.4,
                albedo_tint_strength=0.0,
            ).to_dict(),
        ),
        MaterialPreset(
            preset_id="pixel_grass_64",
            name="64×64 Piksel Çimen",
            category="Pixel Art",
            description="Kilitli 64×64 çözünürlükte Bayer 4×4 dithering'li dikişsiz çimen karosu.",
            resolution=(64, 64),
            layers=(
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Soil & Patches",
                        seed=55,
                        params={"scale": 4.0, "octaves": 4, "persistence": 0.55, "contrast": 1.2},
                    )
                ),
                _layer_dict(
                    Layer(
                        "voronoi",
                        name="Grass Blades",
                        seed=88,
                        blend_mode=BlendMode.OVERLAY,
                        opacity=0.62,
                        params={"scale": 14.0, "jitter": 0.9, "mode": 0, "contrast": 1.35},
                    )
                ),
                _layer_dict(
                    Layer(
                        "color_ramp",
                        name="Mossy Grass Palette",
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        params={"palette_preset": 2, "interpolation": 0},  # Mossy Pixel Grass
                    )
                ),
                _layer_dict(
                    Layer(
                        "pixel_art",
                        name="Pixel Quantize (Bayer)",
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        params={
                            "pixel_resolution": 0,  # Canvas Native 64x64
                            "dither_mode": 2,       # Bayer 4x4
                            "dither_strength": 0.65,
                            "palette_mode": 0,      # Uniform RGB preserving green palette
                            "color_levels": 5,
                        },
                    )
                ),
            ),
            pbr=PBRSettings(
                normal_strength=1.5,
                roughness_base=0.82,
                metallic=0.0,
                ao_strength=0.6,
            ).to_dict(),
        ),
        MaterialPreset(
            preset_id="worn_poster_paper",
            name="Yıpranmış Afiş Kağıdı",
            category="Afiş / 2D",
            description="Lifli kağıt dokusu, kat izleri ve analog film greni ile 1K afiş zemini.",
            resolution=(1024, 1024),
            layers=(
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Paper Fiber",
                        seed=73,
                        params={"scale": 8.0, "octaves": 6, "persistence": 0.6, "contrast": 0.85, "brightness": 0.12},
                    )
                ),
                _layer_dict(
                    Layer(
                        "voronoi",
                        name="Fold Creases",
                        seed=91,
                        blend_mode=BlendMode.MULTIPLY,
                        opacity=0.22,
                        params={"scale": 4.0, "jitter": 0.85, "mode": 3, "contrast": 1.4},
                    )
                ),
                _layer_dict(
                    Layer(
                        "color_ramp",
                        name="Aged Paper Tint",
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        params={"palette_preset": 3, "interpolation": 0},  # Worn Poster Paper
                    )
                ),
                _layer_dict(
                    Layer(
                        "film_grain",
                        name="Analog Grain",
                        seed=404,
                        blend_mode=BlendMode.NORMAL,
                        opacity=0.75,
                        params={"intensity": 0.28, "grain_size": 1.6, "color_grain": 0.18},
                    )
                ),
            ),
            pbr=PBRSettings(
                normal_strength=1.2,
                roughness_base=0.88,
                metallic=0.0,
                ao_strength=0.5,
            ).to_dict(),
        ),
        MaterialPreset(
            preset_id="fractured_basalt",
            name="Kırık Bazalt Kaya",
            category="3D PBR",
            description="Keskin Voronoi kaya çatlakları ve katmanlı bazalt yükseklik haritası.",
            resolution=(512, 512),
            layers=(
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Base Terrain",
                        seed=42,
                        params={"scale": 4.0, "octaves": 5, "persistence": 0.52, "brightness": -0.08},
                    )
                ),
                _layer_dict(
                    Layer(
                        "voronoi",
                        name="Fractured Stone",
                        seed=77,
                        blend_mode=BlendMode.HEIGHT_BLEND,
                        opacity=0.88,
                        height_contrast=0.14,
                        params={"scale": 7.0, "jitter": 0.9, "mode": 3, "contrast": 1.15, "brightness": 0.08},
                    )
                ),
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Micro Ridges",
                        seed=145,
                        blend_mode=BlendMode.OVERLAY,
                        opacity=0.35,
                        params={"scale": 16.0, "octaves": 4, "ridge": True},
                    )
                ),
                _layer_dict(
                    Layer(
                        "color_ramp",
                        name="Basalt Albedo",
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        params={"palette_preset": 4, "interpolation": 0},  # Cold Basalt
                    )
                ),
            ),
            pbr=PBRSettings(
                normal_strength=4.8,
                normal_kernel=1,
                roughness_base=0.64,
                roughness_contrast=1.15,
                roughness_invert=True,
                metallic=0.05,
                ao_radius=16.0,
                ao_strength=1.55,
            ).to_dict(),
        ),
        MaterialPreset(
            preset_id="mkc_halftone_poster",
            name="MKC Halftone Afiş",
            category="Afiş / 2D",
            description="Burnt Orange (#EA580C) ve Space Black (#08090D) 45° baskı noktalama dokusu.",
            resolution=(512, 512),
            layers=(
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Base Wave",
                        seed=21,
                        params={"scale": 4.0, "octaves": 4, "contrast": 1.35},
                    )
                ),
                _layer_dict(
                    Layer(
                        "halftone",
                        name="Burnt Orange Halftone",
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        params={
                            "dot_density": 44.0,
                            "angle": 45.0,
                            "pattern": 0,
                            "contrast": 1.25,
                            "color_mode": 0,
                            "ink_color": (0.918, 0.345, 0.047),
                            "paper_color": (0.031, 0.035, 0.051),
                        },
                    )
                ),
            ),
            pbr=PBRSettings(normal_strength=0.8, roughness_base=0.75, metallic=0.0).to_dict(),
        ),
        MaterialPreset(
            preset_id="alpha_grunge_overlay",
            name="Şeffaf Grunge Overlay",
            category="Afiş / 2D",
            description="Afiş ve grafik tasarım kaplamaları için şeffaf arka planlı yıpranma dokusu.",
            resolution=(512, 512),
            layers=(
                _layer_dict(
                    Layer(
                        "perlin_fbm",
                        name="Grunge Noise",
                        seed=303,
                        params={"scale": 6.0, "octaves": 6, "persistence": 0.62, "contrast": 1.4},
                    )
                ),
                _layer_dict(
                    Layer(
                        "voronoi",
                        name="Speckle Scratches",
                        seed=409,
                        blend_mode=BlendMode.MULTIPLY,
                        opacity=0.6,
                        params={"scale": 14.0, "jitter": 0.95, "mode": 2, "contrast": 1.6},
                    )
                ),
                _layer_dict(
                    Layer(
                        "alpha_overlay",
                        name="Transparent Mask",
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        params={
                            "threshold": 0.42,
                            "softness": 0.14,
                            "invert_mask": False,
                            "tint_color": (0.945, 0.929, 0.902),
                        },
                    )
                ),
            ),
            pbr=PBRSettings(normal_strength=1.0, roughness_base=0.8, metallic=0.0).to_dict(),
        ),
    )


BUILTIN_PRESETS: tuple[MaterialPreset, ...] = _build_builtin_presets()


def _slugify(name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in name.strip())
    slug = "_".join(part for part in slug.split("_") if part)
    return slug or "custom_preset"


def save_user_preset(
    name: str,
    category: str,
    stack: LayerStack,
    pbr_settings: PBRSettings,
    *,
    description: str = "",
    user_dir: Path | None = None,
) -> MaterialPreset:
    """Persist the user's current non-destructive layer graph as a reusable JSON preset."""
    target_dir = Path(user_dir) if user_dir is not None else DEFAULT_USER_PRESETS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    preset_id = _slugify(name)
    file_path = target_dir / f"{preset_id}.json"
    layers_clean = []
    for item in stack.to_dict()["layers"]:
        copy = dict(item)
        copy.pop("id", None)
        layers_clean.append(copy)

    preset = MaterialPreset(
        preset_id=preset_id,
        name=name.strip() or "Özel Şablon",
        category=category.strip() or "Özel",
        description=description.strip() or f"Kullanıcı şablonu ({stack.resolution[0]}×{stack.resolution[1]})",
        resolution=stack.resolution,
        layers=tuple(layers_clean),
        pbr=pbr_settings.to_dict(),
        is_builtin=False,
        file_path=file_path,
    )

    tmp = file_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(preset.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(file_path)
    return preset


def load_user_presets(user_dir: Path | None = None) -> list[MaterialPreset]:
    """Load all valid user-saved JSON presets from the presets directory."""
    target_dir = Path(user_dir) if user_dir is not None else DEFAULT_USER_PRESETS_DIR
    if not target_dir.is_dir():
        return []

    loaded: list[MaterialPreset] = []
    for json_file in sorted(target_dir.glob("*.json")):
        try:
            raw = json.loads(json_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("layers"), list):
                loaded.append(
                    MaterialPreset.from_dict(raw, is_builtin=False, file_path=json_file)
                )
        except Exception:  # noqa: BLE001
            continue
    return loaded


def delete_user_preset(preset: MaterialPreset) -> bool:
    """Delete a user-created preset file from disk (never deletes built-ins)."""
    if preset.is_builtin or preset.file_path is None:
        return False
    if preset.file_path.is_file():
        preset.file_path.unlink()
        return True
    return False


def render_preset_thumbnail(
    engine: ComputeEngine,
    preset: MaterialPreset,
    size: tuple[int, int] = (96, 96),
) -> np.ndarray:
    """Render a compact (H, W, 4) uint8 RGBA thumbnail for a preset without disturbing main cache."""
    doc = preset.to_document()
    thumb_res = preset.resolution if (preset.resolution[0] <= size[0] and preset.resolution[1] <= size[1]) else size
    doc.stack.set_resolution(thumb_res[0], thumb_res[1])

    with ComputeEngine(resolution=thumb_res, enable_checkpoints=False) as thumb_eng:
        arr = thumb_eng.render_to_numpy(doc.stack, flip_y=True)

    clamped = np.clip(arr, 0.0, 1.0)
    return np.ascontiguousarray(np.rint(clamped * 255.0).astype(np.uint8))
