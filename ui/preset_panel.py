"""Left Panel Tab: Visual Thumbnail Preset Library (Built-in + User Custom Presets)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.engine import ComputeEngine
from core.presets import (
    BUILTIN_PRESETS,
    MaterialPreset,
    load_user_presets,
    render_preset_thumbnail,
)
from ui.i18n import tr, tr_category, tr_preset_desc, tr_preset_name
from ui.theme import COLORS


PRESET_CATEGORIES: tuple[str, ...] = ("Tümü", "3D PBR", "Pixel Art", "Afiş / 2D", "Özel")


class _PresetCard(QFrame):
    """Clickable preset tile with live GPU thumbnail, title, resolution badge & optional delete."""

    clicked = Signal(object)       # MaterialPreset
    delete_clicked = Signal(object)  # MaterialPreset

    def __init__(
        self,
        preset: MaterialPreset,
        pixmap: QPixmap,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.preset = preset
        self.setObjectName("presetCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        display_name = tr_preset_name(preset.preset_id, preset.name)
        display_desc = tr_preset_desc(preset.preset_id, preset.description)
        self.setToolTip(f"{display_name}\n{display_desc}")
        self.setStyleSheet(
            f"QFrame#presetCard {{ background-color: {COLORS['bg_surface']}; "
            f"border: 1px solid {COLORS['border_subtle']}; border-radius: 5px; }}"
            f"QFrame#presetCard:hover {{ background-color: {COLORS['bg_hover']}; "
            f"border-color: {COLORS['accent']}; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        thumb_lbl = QLabel()
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setFixedHeight(88)
        thumb_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_void']}; "
            f"border: 1px solid {COLORS['border_subtle']}; border-radius: 3px;"
        )
        if not pixmap.isNull():
            mode = (
                Qt.TransformationMode.FastTransformation
                if preset.resolution[0] <= 128
                else Qt.TransformationMode.SmoothTransformation
            )
            thumb_lbl.setPixmap(
                pixmap.scaled(84, 84, Qt.AspectRatioMode.KeepAspectRatio, mode)
            )
        layout.addWidget(thumb_lbl)

        name_lbl = QLabel(display_name)
        name_lbl.setStyleSheet(
            f"color: {COLORS['text_primary']}; font-size: 11px; "
            "font-weight: 600; background: transparent; border: none;"
        )
        name_lbl.setWordWrap(True)
        layout.addWidget(name_lbl)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(4)

        meta = QLabel(f"{preset.resolution[0]}×{preset.resolution[1]}")
        meta.setProperty("role", "mono-muted")
        meta.setStyleSheet(
            f"color: {COLORS['accent_hover']}; font-size: 9px; background: transparent; border: none;"
        )
        footer.addWidget(meta)
        footer.addStretch(1)

        if not preset.is_builtin:
            del_btn = QPushButton("×")
            del_btn.setFixedSize(18, 18)
            del_btn.setProperty("variant", "danger")
            del_btn.setToolTip(tr("tip_del_preset"))
            del_btn.setStyleSheet(
                "QPushButton { padding: 0px; font-size: 11px; border-radius: 3px; }"
            )
            del_btn.clicked.connect(lambda: self.delete_clicked.emit(self.preset))
            footer.addWidget(del_btn)

        layout.addLayout(footer)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.preset)
            event.accept()
            return
        super().mousePressEvent(event)


class PresetPanel(QWidget):
    """Preset library tab with category filters, live GPU thumbnails, and custom save."""

    preset_applied = Signal(object)   # MaterialPreset
    save_current_requested = Signal()
    preset_deleted = Signal(object)   # MaterialPreset

    def __init__(
        self,
        user_presets_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.user_presets_dir = user_presets_dir
        self._active_category: str = "Tümü"
        self._thumb_cache: dict[str, QPixmap] = {}
        self._presets: list[MaterialPreset] = []
        self._engine: ComputeEngine | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # Category filter strip (2 compact rows to prevent truncation in narrow left pane)
        cat_grid = QGridLayout()
        cat_grid.setContentsMargins(0, 0, 0, 0)
        cat_grid.setSpacing(4)
        self._cat_group = QButtonGroup(self)
        self._cat_group.setExclusive(True)
        self._cat_buttons: dict[str, QPushButton] = {}
        positions = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))
        for cat, (r, c) in zip(PRESET_CATEGORIES, positions):
            btn = QPushButton(tr_category(cat))
            btn.setCheckable(True)
            btn.setChecked(cat == "Tümü")
            btn.setProperty("variant", "pill")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, category=cat: self.set_category(category))
            self._cat_group.addButton(btn)
            self._cat_buttons[cat] = btn
            cat_grid.addWidget(btn, r, c)
        root.addLayout(cat_grid)

        # Scrollable 2-column preset thumbnail grid
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._grid_host = QWidget()
        self._grid_host.setStyleSheet(f"background-color: {COLORS['bg_input']};")
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(6, 6, 6, 6)
        self._grid.setSpacing(6)
        scroll.setWidget(self._grid_host)
        root.addWidget(scroll, 1)

        # Save current layer graph as custom preset button
        self.save_btn = QPushButton(tr("btn_save_preset"))
        self.save_btn.setProperty("variant", "primary")
        self.save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_btn.clicked.connect(self.save_current_requested.emit)
        root.addWidget(self.save_btn)

    def retranslate_ui(self) -> None:
        for cat, btn in self._cat_buttons.items():
            btn.setText(tr_category(cat))
        self.save_btn.setText(tr("btn_save_preset"))
        if self._presets:
            self._rebuild_grid()

    def bind_engine(self, engine: ComputeEngine) -> None:
        self._engine = engine

    def set_category(self, category: str) -> None:
        self._active_category = category
        self._rebuild_grid()

    def reload_presets(self, *, invalidate_cache: bool = False) -> None:
        """Load built-in + user presets and refresh thumbnail cards."""
        if invalidate_cache:
            self._thumb_cache.clear()
        user_list = load_user_presets(self.user_presets_dir)
        self._presets = list(BUILTIN_PRESETS) + user_list
        self._rebuild_grid()

    def all_presets(self) -> list[MaterialPreset]:
        return list(self._presets)

    def _get_thumbnail(self, preset: MaterialPreset) -> QPixmap:
        cache_key = f"{preset.preset_id}:{preset.file_path}"
        if cache_key in self._thumb_cache:
            return self._thumb_cache[cache_key]
        if self._engine is None:
            return QPixmap()

        rgba_u8 = render_preset_thumbnail(self._engine, preset, size=(96, 96))
        h, w, _ = rgba_u8.shape
        qimg = QImage(rgba_u8.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
        pix = QPixmap.fromImage(qimg)
        self._thumb_cache[cache_key] = pix
        return pix

    def _rebuild_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        filtered = [
            p
            for p in self._presets
            if self._active_category == "Tümü"
            or (self._active_category == "Özel" and not p.is_builtin)
            or p.category == self._active_category
        ]

        if not filtered:
            empty = QLabel(tr("empty_presets"))
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setProperty("role", "mono-muted")
            empty.setStyleSheet(
                f"color: {COLORS['text_muted']}; padding: 24px 8px; background: transparent;"
            )
            self._grid.addWidget(empty, 0, 0, 1, 2)
            return

        for idx, preset in enumerate(filtered):
            card = _PresetCard(preset, self._get_thumbnail(preset))
            card.clicked.connect(self.preset_applied.emit)
            card.delete_clicked.connect(self.preset_deleted.emit)
            self._grid.addWidget(card, idx // 2, idx % 2)

        self._grid.setRowStretch((len(filtered) + 1) // 2 + 1, 1)
