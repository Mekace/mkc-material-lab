"""QUndoStack-based Undo / Redo Commands for MKC's Material Lab (UI layer only).

Supports structural layer stack operations (add, remove, duplicate, reorder,
reset, resolution, dropped assets) and fine-grained property/slider mutations
with automatic `mergeWith` coalescing so continuous slider drags undo in a
single crisp step while preserving upstream GPU checkpoints.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any
import zlib

from PySide6.QtGui import QUndoCommand

from core.layer import LayerStack
from core.pbr import PBRSettings
from core.schema import BlendMode

if TYPE_CHECKING:
    from ui.main_window import MainWindow


def _stable_merge_id(namespace: str, key: str) -> int:
    """Derive a deterministic positive 31-bit integer QUndoCommand ID for mergeWith."""
    raw = f"{namespace}:{key}".encode("utf-8")
    return 1000 + (zlib.crc32(raw) & 0x3FFFFFFF)


class DocumentSnapshotCommand(QUndoCommand):
    """Undoable structural mutation backed by lightweight non-destructive JSON dicts."""

    def __init__(
        self,
        window: MainWindow,
        text: str,
        *,
        before_stack: dict[str, Any],
        after_stack: dict[str, Any],
        before_selected_id: str | None,
        after_selected_id: str | None,
        before_pbr: dict[str, Any] | None = None,
        after_pbr: dict[str, Any] | None = None,
        switch_inspector_to_layer: bool = False,
    ) -> None:
        super().__init__(text)
        self._window = window
        self._before_stack = copy.deepcopy(before_stack)
        self._after_stack = copy.deepcopy(after_stack)
        self._before_selected_id = before_selected_id
        self._after_selected_id = after_selected_id
        self._before_pbr = copy.deepcopy(before_pbr) if before_pbr is not None else None
        self._after_pbr = copy.deepcopy(after_pbr) if after_pbr is not None else None
        self._switch_inspector = switch_inspector_to_layer

    def _apply(
        self,
        stack_dict: dict[str, Any],
        selected_id: str | None,
        pbr_dict: dict[str, Any] | None,
        *,
        is_redo: bool,
    ) -> None:
        self._window._apply_document_snapshot(
            LayerStack.from_dict(copy.deepcopy(stack_dict)),
            selected_id,
            PBRSettings.from_dict(copy.deepcopy(pbr_dict)) if pbr_dict is not None else None,
            switch_inspector_to_layer=(is_redo and self._switch_inspector),
        )

    def undo(self) -> None:
        self._apply(
            self._before_stack,
            self._before_selected_id,
            self._before_pbr,
            is_redo=False,
        )

    def redo(self) -> None:
        self._apply(
            self._after_stack,
            self._after_selected_id,
            self._after_pbr,
            is_redo=True,
        )


class LayerPropertyCommand(QUndoCommand):
    """Fine-grained single-layer mutation that preserves upstream GPU checkpoints.

    Consecutive edits to the same `(layer_id, prop_kind, prop_key)` coalesce
    via `mergeWith()` so dragging a slider creates a single undo step.
    """

    def __init__(
        self,
        window: MainWindow,
        text: str,
        *,
        layer_id: str,
        prop_kind: str,  # "param" | "custom_uniform" | "opacity" | "blend" | "enabled" | "height_contrast" | "seed" | "name"
        before_value: Any,
        after_value: Any,
        prop_key: str = "",
        mergeable: bool = True,
    ) -> None:
        super().__init__(text)
        self._window = window
        self._layer_id = layer_id
        self._prop_kind = prop_kind
        self._prop_key = prop_key
        self._before = copy.deepcopy(before_value)
        self._after = copy.deepcopy(after_value)
        self._mergeable = mergeable
        self._first_redo = True
        self._cmd_id = (
            _stable_merge_id("layer_prop", f"{layer_id}:{prop_kind}:{prop_key}")
            if mergeable
            else -1
        )

    def id(self) -> int:
        return self._cmd_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not self._mergeable or not isinstance(other, LayerPropertyCommand):
            return False
        if (
            other._layer_id != self._layer_id
            or other._prop_kind != self._prop_kind
            or other._prop_key != self._prop_key
        ):
            return False
        self._after = copy.deepcopy(other._after)
        return True

    def _apply(self, value: Any, *, full_ui_sync: bool) -> None:
        self._window._apply_layer_property(
            self._layer_id,
            self._prop_kind,
            self._prop_key,
            copy.deepcopy(value),
            full_ui_sync=full_ui_sync,
        )

    def undo(self) -> None:
        self._apply(self._before, full_ui_sync=True)

    def redo(self) -> None:
        # Avoid tearing down Inspector widgets mid-drag on the initial push(),
        # while always performing full UI sync on subsequent Ctrl+Y redos.
        need_full_sync = not self._first_redo
        self._first_redo = False
        self._apply(self._after, full_ui_sync=need_full_sync)


class PBRSettingsCommand(QUndoCommand):
    """Undoable PBR derivation settings edit with per-field slider merging."""

    def __init__(
        self,
        window: MainWindow,
        text: str,
        *,
        before_pbr: dict[str, Any],
        after_pbr: dict[str, Any],
    ) -> None:
        super().__init__(text)
        self._window = window
        self._before = copy.deepcopy(before_pbr)
        self._after = copy.deepcopy(after_pbr)
        self._first_redo = True
        changed_keys = sorted(
            k for k in set(self._before.keys()) | set(self._after.keys())
            if self._before.get(k) != self._after.get(k)
        )
        self._changed_sig = ",".join(changed_keys)
        self._cmd_id = (
            _stable_merge_id("pbr", self._changed_sig) if len(changed_keys) == 1 else -1
        )

    def id(self) -> int:
        return self._cmd_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if self._cmd_id < 0 or not isinstance(other, PBRSettingsCommand):
            return False
        if other._changed_sig != self._changed_sig:
            return False
        self._after = copy.deepcopy(other._after)
        return True

    def undo(self) -> None:
        self._window._apply_pbr_settings_state(
            PBRSettings.from_dict(copy.deepcopy(self._before)),
            sync_ui=True,
        )

    def redo(self) -> None:
        sync_ui = not self._first_redo
        self._first_redo = False
        self._window._apply_pbr_settings_state(
            PBRSettings.from_dict(copy.deepcopy(self._after)),
            sync_ui=sync_ui,
        )


def apply_property_to_layer(
    layer: Any,
    prop_kind: str,
    prop_key: str,
    value: Any,
) -> bool:
    """Mutate a single Layer attribute safely and trigger dirty flags."""
    if prop_kind == "param":
        return bool(layer.set_param(prop_key, value))
    if prop_kind == "custom_uniform":
        return bool(layer.set_custom_uniform(prop_key, value))
    if prop_kind == "opacity":
        return bool(layer.set_opacity(float(value)))
    if prop_kind == "blend":
        mode = BlendMode(value) if not isinstance(value, BlendMode) else value
        return bool(layer.set_blend_mode(mode))
    if prop_kind == "enabled":
        return bool(layer.set_enabled(bool(value)))
    if prop_kind == "height_contrast":
        return bool(layer.set_height_contrast(float(value)))
    if prop_kind == "seed":
        return bool(layer.set_seed(int(value)))
    if prop_kind == "name":
        if layer.name == str(value):
            return False
        layer.name = str(value)
        return True
    return False
