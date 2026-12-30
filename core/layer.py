"""Non-destructive Layer and LayerStack data structures with Dirty Flag tracking.

Stores strictly declarative parameters, seeds, blend settings, ordering, and
resolution — zero pixel buffers are stored in the document model.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from core.schema import BlendMode, LayerTypeSpec, get_layer_spec


class Layer:
    """Single non-destructive procedural layer with fine-grained dirty flags."""

    def __init__(
        self,
        layer_type: str,
        name: str | None = None,
        *,
        layer_id: str | None = None,
        enabled: bool = True,
        blend_mode: BlendMode | str = BlendMode.NORMAL,
        opacity: float = 1.0,
        height_contrast: float = 0.15,
        seed: int = 42,
        params: dict[str, Any] | None = None,
        custom_uniforms: dict[str, Any] | None = None,
    ) -> None:
        self._spec: LayerTypeSpec = get_layer_spec(layer_type)
        self.id: str = layer_id or uuid4().hex[:12]
        self.layer_type: str = self._spec.type_id
        self.name: str = name or self._spec.display_name
        self._enabled: bool = bool(enabled)
        self._blend_mode: BlendMode = (
            BlendMode.from_name(blend_mode)
            if isinstance(blend_mode, str)
            else BlendMode(blend_mode)
        )
        self._opacity: float = max(0.0, min(1.0, float(opacity)))
        self._height_contrast: float = max(0.001, min(1.0, float(height_contrast)))
        self._seed: int = int(seed)

        self._params: dict[str, Any] = self._spec.default_params()
        if params:
            for key, value in params.items():
                param_spec = self._spec.get_param_spec(key)
                self._params[key] = param_spec.coerce(value)
        self._custom_uniforms: dict[str, Any] = dict(custom_uniforms) if custom_uniforms else {}

        # Dirty flags:
        # - source_dirty: layer's own shader output must be regenerated.
        # - composite_dirty: layer (and everything above it) must be recomposited.
        self.source_dirty: bool = True
        self.composite_dirty: bool = True

    @property
    def spec(self) -> LayerTypeSpec:
        return self._spec

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def blend_mode(self) -> BlendMode:
        return self._blend_mode

    @property
    def opacity(self) -> float:
        return self._opacity

    @property
    def height_contrast(self) -> float:
        return self._height_contrast

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def params(self) -> dict[str, Any]:
        """Return a shallow copy of current parameter values."""
        return dict(self._params)

    @property
    def custom_uniforms(self) -> dict[str, Any]:
        """Return a shallow copy of dynamic custom GLSL uniform values."""
        return dict(self._custom_uniforms)

    def get_custom_uniform(self, key: str, default: Any = None) -> Any:
        return self._custom_uniforms.get(key, default)

    def set_custom_uniform(self, key: str, value: Any) -> bool:
        if self._custom_uniforms.get(key) == value:
            return False
        self._custom_uniforms[key] = value
        self.source_dirty = True
        if self._enabled:
            self.composite_dirty = True
        return True

    def clear_custom_uniforms(self) -> None:
        if self._custom_uniforms:
            self._custom_uniforms.clear()
            self.source_dirty = True
            if self._enabled:
                self.composite_dirty = True

    def get_param(self, key: str) -> Any:
        self._spec.get_param_spec(key)
        return self._params[key]

    def set_param(self, key: str, value: Any) -> bool:
        """Update a shader parameter. Marks source & composite dirty only on change."""
        param_spec = self._spec.get_param_spec(key)
        coerced = param_spec.coerce(value)
        if self._params.get(key) == coerced:
            return False
        self._params[key] = coerced
        self.source_dirty = True
        if self._enabled:
            self.composite_dirty = True
        return True

    def set_params(self, updates: dict[str, Any]) -> bool:
        """Batch-update multiple parameters. Returns True if any value changed."""
        changed = False
        for key, value in updates.items():
            if self.set_param(key, value):
                changed = True
        return changed

    def set_seed(self, seed: int) -> bool:
        coerced = int(seed)
        if self._seed == coerced:
            return False
        self._seed = coerced
        self.source_dirty = True
        if self._enabled:
            self.composite_dirty = True
        return True

    def set_enabled(self, enabled: bool) -> bool:
        coerced = bool(enabled)
        if self._enabled == coerced:
            return False
        self._enabled = coerced
        self.composite_dirty = True
        return True

    def set_blend_mode(self, mode: BlendMode | str) -> bool:
        coerced = BlendMode.from_name(mode) if isinstance(mode, str) else BlendMode(mode)
        if self._blend_mode == coerced:
            return False
        self._blend_mode = coerced
        self.composite_dirty = True
        return True

    def set_opacity(self, opacity: float) -> bool:
        coerced = max(0.0, min(1.0, float(opacity)))
        if self._opacity == coerced:
            return False
        self._opacity = coerced
        self.composite_dirty = True
        return True

    def set_height_contrast(self, contrast: float) -> bool:
        coerced = max(0.001, min(1.0, float(contrast)))
        if self._height_contrast == coerced:
            return False
        self._height_contrast = coerced
        self.composite_dirty = True
        return True

    def build_uniforms(self, resolution: tuple[int, int]) -> dict[str, Any]:
        """Convert layer seed, resolution, and schema parameters to GLSL uniforms."""
        uniforms: dict[str, Any] = {
            "u_resolution": (float(resolution[0]), float(resolution[1])),
            "u_seed": int(self._seed),
        }
        for spec in self._spec.params:
            uniforms[spec.uniform_name] = spec.to_uniform_value(self._params[spec.name])
        return uniforms

    def to_dict(self) -> dict[str, Any]:
        """Serialize layer definition without any pixel data."""
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "layer_type": self.layer_type,
            "enabled": self._enabled,
            "blend_mode": self._blend_mode.name,
            "opacity": self._opacity,
            "height_contrast": self._height_contrast,
            "seed": self._seed,
            "params": dict(self._params),
        }
        if self._custom_uniforms:
            data["custom_uniforms"] = {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in self._custom_uniforms.items()
            }
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Layer:
        raw_cu = data.get("custom_uniforms")
        parsed_cu: dict[str, Any] | None = None
        if isinstance(raw_cu, dict):
            parsed_cu = {
                k: tuple(v) if isinstance(v, list) else v for k, v in raw_cu.items()
            }
        return cls(
            layer_type=data["layer_type"],
            name=data.get("name"),
            layer_id=data.get("id"),
            enabled=data.get("enabled", True),
            blend_mode=data.get("blend_mode", BlendMode.NORMAL),
            opacity=data.get("opacity", 1.0),
            height_contrast=data.get("height_contrast", 0.15),
            seed=data.get("seed", 42),
            params=data.get("params", {}),
            custom_uniforms=parsed_cu,
        )


class LayerStack:
    """Ordered non-destructive stack of procedural layers with dirty range tracking."""

    def __init__(
        self,
        resolution: tuple[int, int] = (512, 512),
        layers: list[Layer] | None = None,
    ) -> None:
        self._resolution: tuple[int, int] = self._validate_resolution(resolution)
        self._layers: list[Layer] = list(layers) if layers else []
        self._structure_dirty_from: int | None = 0 if self._layers else None

    @staticmethod
    def _validate_resolution(resolution: tuple[int, int]) -> tuple[int, int]:
        w, h = int(resolution[0]), int(resolution[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"Resolution must be positive, got {w}x{h}.")
        return (w, h)

    @property
    def resolution(self) -> tuple[int, int]:
        return self._resolution

    @property
    def layers(self) -> list[Layer]:
        return list(self._layers)

    def __len__(self) -> int:
        return len(self._layers)

    def __getitem__(self, index: int) -> Layer:
        return self._layers[index]

    def _mark_structure_dirty(self, index: int) -> None:
        idx = max(0, index)
        if self._structure_dirty_from is None or idx < self._structure_dirty_from:
            self._structure_dirty_from = idx

    def set_resolution(self, width: int, height: int) -> bool:
        new_res = self._validate_resolution((width, height))
        if new_res == self._resolution:
            return False
        self._resolution = new_res
        self.mark_all_dirty()
        return True

    def add_layer(self, layer: Layer, index: int | None = None) -> int:
        if index is None or index >= len(self._layers):
            insert_idx = len(self._layers)
            self._layers.append(layer)
        else:
            insert_idx = max(0, index)
            self._layers.insert(insert_idx, layer)
        layer.composite_dirty = True
        self._mark_structure_dirty(insert_idx)
        return insert_idx

    def remove_layer(self, index_or_id: int | str) -> Layer:
        idx = self._resolve_index(index_or_id)
        removed = self._layers.pop(idx)
        self._mark_structure_dirty(idx)
        return removed

    def move_layer(self, old_index: int, new_index: int) -> None:
        if not (0 <= old_index < len(self._layers)):
            raise IndexError(f"Layer index out of range: {old_index}")
        target = max(0, min(len(self._layers) - 1, new_index))
        if old_index == target:
            return
        layer = self._layers.pop(old_index)
        self._layers.insert(target, layer)
        self._mark_structure_dirty(min(old_index, target))

    def get_by_id(self, layer_id: str) -> Layer:
        idx = self._resolve_index(layer_id)
        return self._layers[idx]

    def _resolve_index(self, index_or_id: int | str) -> int:
        if isinstance(index_or_id, int):
            if not (0 <= index_or_id < len(self._layers)):
                raise IndexError(f"Layer index out of range: {index_or_id}")
            return index_or_id
        for idx, layer in enumerate(self._layers):
            if layer.id == index_or_id:
                return idx
        raise KeyError(f"Layer with id '{index_or_id}' not found.")

    def first_dirty_index(self) -> int | None:
        """Return the earliest layer index requiring recomputation, or None if clean."""
        earliest: int | None = self._structure_dirty_from
        for idx, layer in enumerate(self._layers):
            if layer.composite_dirty or (layer.enabled and layer.source_dirty):
                if earliest is None or idx < earliest:
                    earliest = idx
                break
        return earliest

    def mark_all_dirty(self) -> None:
        for layer in self._layers:
            layer.source_dirty = True
            layer.composite_dirty = True
        self._structure_dirty_from = 0

    def clear_structure_dirty(self) -> None:
        self._structure_dirty_from = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolution": [self._resolution[0], self._resolution[1]],
            "layers": [layer.to_dict() for layer in self._layers],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerStack:
        res = data.get("resolution", [512, 512])
        layers = [Layer.from_dict(item) for item in data.get("layers", [])]
        return cls(resolution=(int(res[0]), int(res[1])), layers=layers)
