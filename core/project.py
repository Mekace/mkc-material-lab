"""Non-destructive JSON project persistence for MKC's Material Lab.

Project files (.json) store strictly metadata, canvas resolution, layer order,
layer types, blend modes, opacity, seeds, and procedural parameters — never raw
pixel buffers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from core.layer import Layer, LayerStack
from core.pbr import PBRSettings
from core.schema import BlendMode


APP_ID = "mkc-material-lab"
APP_TITLE = "MKC's Material Lab"
PROJECT_SCHEMA_VERSION = 1


class ProjectFileError(ValueError):
    """Raised when a .json project file cannot be parsed or validated."""


@dataclass
class ProjectDocument:
    """In-memory representation of a non-destructive MKC's Material Lab project."""

    name: str = "Untitled Material"
    stack: LayerStack = field(default_factory=lambda: LayerStack(resolution=(512, 512)))
    schema_version: int = PROJECT_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)
    file_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize document to a JSON-compatible dictionary without pixel data."""
        stack_data = self.stack.to_dict()
        return {
            "app": APP_ID,
            "app_title": APP_TITLE,
            "schema_version": int(self.schema_version),
            "name": self.name,
            "resolution": stack_data["resolution"],
            "layers": stack_data["layers"],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        file_path: Path | None = None,
    ) -> ProjectDocument:
        """Validate and construct a ProjectDocument from parsed JSON data."""
        if not isinstance(data, dict):
            raise ProjectFileError("Project root must be a JSON object.")

        app_id = data.get("app")
        if app_id is not None and app_id != APP_ID:
            raise ProjectFileError(
                f"Unsupported project application identifier '{app_id}' "
                f"(expected '{APP_ID}')."
            )

        schema_version = data.get("schema_version", 1)
        if not isinstance(schema_version, int) or schema_version < 1:
            raise ProjectFileError(f"Invalid schema_version: {schema_version!r}")
        if schema_version > PROJECT_SCHEMA_VERSION:
            raise ProjectFileError(
                f"Project schema_version {schema_version} is newer than supported "
                f"version {PROJECT_SCHEMA_VERSION}."
            )

        resolution = data.get("resolution")
        if (
            not isinstance(resolution, list)
            or len(resolution) != 2
            or not all(isinstance(v, int) and v > 0 for v in resolution)
        ):
            raise ProjectFileError(
                f"Invalid 'resolution' field: {resolution!r}. Expected [width, height]."
            )

        raw_layers = data.get("layers")
        if not isinstance(raw_layers, list):
            raise ProjectFileError("Invalid 'layers' field: expected a list of layer objects.")

        try:
            stack = LayerStack.from_dict(
                {
                    "resolution": resolution,
                    "layers": raw_layers,
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProjectFileError(f"Invalid layer definition in project file: {exc}") from exc

        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ProjectFileError("Invalid 'metadata' field: expected a JSON object.")

        default_name = file_path.stem if file_path is not None else "Untitled Material"
        name = str(data.get("name") or default_name)

        return cls(
            name=name,
            stack=stack,
            schema_version=schema_version,
            metadata=dict(metadata),
            file_path=file_path,
        )


def save_project(document: ProjectDocument, path: str | Path) -> Path:
    """Atomically write a ProjectDocument to disk as formatted UTF-8 JSON."""
    target = Path(path)
    if target.suffix.lower() != ".json":
        target = target.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = json.dumps(document.to_dict(), indent=2, ensure_ascii=False) + "\n"
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(target)

    document.file_path = target
    return target


def load_project(path: str | Path) -> ProjectDocument:
    """Load and validate a non-destructive ProjectDocument from a .json file."""
    source = Path(path)
    if not source.is_file():
        raise ProjectFileError(f"Project file not found: {source}")

    try:
        raw_text = source.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except OSError as exc:
        raise ProjectFileError(f"Could not read project file '{source}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ProjectFileError(f"Malformed JSON in '{source}': {exc}") from exc

    return ProjectDocument.from_dict(data, file_path=source)


def create_default_project(resolution: tuple[int, int] = (512, 512)) -> ProjectDocument:
    """Create a starter multi-layer procedural material for new sessions."""
    stack = LayerStack(resolution=resolution)
    stack.add_layer(
        Layer(
            "perlin_fbm",
            name="Base Terrain",
            seed=42,
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
            params={
                "scale": 4.0,
                "octaves": 5,
                "persistence": 0.52,
                "brightness": -0.08,
                "seamless": True,
            },
        )
    )
    stack.add_layer(
        Layer(
            "voronoi",
            name="Fractured Stone",
            seed=77,
            blend_mode=BlendMode.HEIGHT_BLEND,
            opacity=0.88,
            height_contrast=0.14,
            params={
                "scale": 7.0,
                "jitter": 0.9,
                "mode": 3,
                "contrast": 1.15,
                "brightness": 0.08,
                "seamless": True,
            },
        )
    )
    return ProjectDocument(
        name="Fractured Stone Base",
        stack=stack,
        metadata={
            "pbr": PBRSettings(
                normal_strength=4.2,
                normal_kernel=1,
                roughness_base=0.58,
                roughness_contrast=1.1,
                roughness_invert=True,
                ao_radius=16.0,
                ao_strength=1.45,
                albedo_tint_strength=0.35,
                albedo_color_dark=(0.14, 0.13, 0.12),
                albedo_color_light=(0.76, 0.72, 0.67),
            ).to_dict()
        },
    )
