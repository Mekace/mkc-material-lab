"""Left Panel: Non-destructive Layer Stack management widget."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.layer import Layer, LayerStack
from core.schema import LAYER_REGISTRY, BlendMode, LayerCategory
from ui.i18n import tr
from ui.preset_panel import PresetPanel
from ui.theme import COLORS


class _LayerRowWidget(QWidget):
    """Compact blueprint layer card embedded inside each QListWidgetItem."""

    visibility_toggled = Signal(str, bool)

    def __init__(self, layer: Layer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.layer_id = layer.id
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(8)

        # Visibility toggle button
        self.vis_btn = QPushButton("●" if layer.enabled else "○")
        self.vis_btn.setCheckable(True)
        self.vis_btn.setChecked(layer.enabled)
        self.vis_btn.setFixedSize(24, 24)
        self.vis_btn.setToolTip(tr("tip_vis"))
        self.vis_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._style_vis_button(layer.enabled)
        self.vis_btn.toggled.connect(self._on_vis_toggled)
        layout.addWidget(self.vis_btn)

        # Name + type subtitle
        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(1)

        self.name_label = QLabel(layer.name)
        name_color = COLORS["text_primary"] if layer.enabled else COLORS["text_muted"]
        self.name_label.setStyleSheet(
            f"background: transparent; font-weight: 600; font-size: 12px; color: {name_color};"
        )
        info_col.addWidget(self.name_label)

        meta_text = f"{layer.spec.type_id.upper().replace('_', ' ')} · SEED {layer.seed}"
        self.meta_label = QLabel(meta_text)
        self.meta_label.setProperty("role", "mono-muted")
        self.meta_label.setStyleSheet(
            f"background: transparent; font-size: 9px; color: {COLORS['text_muted']};"
        )
        info_col.addWidget(self.meta_label)
        layout.addLayout(info_col, 1)

        # Blend mode & opacity readout pill
        pct = int(round(layer.opacity * 100))
        pill_text = f"{layer.blend_mode.display_name}\n{pct}%"
        self.blend_pill = QLabel(pill_text)
        self.blend_pill.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.blend_pill.setProperty("role", "mono-muted")
        pill_color = COLORS["accent"] if layer.enabled else COLORS["text_muted"]
        self.blend_pill.setStyleSheet(
            f"background: transparent; font-size: 9px; color: {pill_color};"
        )
        layout.addWidget(self.blend_pill)

    def _style_vis_button(self, enabled: bool) -> None:
        self.vis_btn.setText("●" if enabled else "○")
        if enabled:
            self.vis_btn.setStyleSheet(
                f"QPushButton {{ background: {COLORS['bg_input']}; "
                f"border: 1px solid {COLORS['accent']}; border-radius: 3px; "
                f"color: {COLORS['accent']}; font-size: 12px; padding: 0px; }}"
                f"QPushButton:hover {{ background: {COLORS['bg_hover']}; }}"
            )
        else:
            self.vis_btn.setStyleSheet(
                f"QPushButton {{ background: {COLORS['bg_input']}; "
                f"border: 1px solid {COLORS['border_subtle']}; border-radius: 3px; "
                f"color: {COLORS['text_muted']}; font-size: 12px; padding: 0px; }}"
                f"QPushButton:hover {{ border-color: {COLORS['border_strong']}; }}"
            )

    def _on_vis_toggled(self, checked: bool) -> None:
        self._style_vis_button(checked)
        self.visibility_toggled.emit(self.layer_id, checked)


class _ReorderableLayerList(QListWidget):
    """QListWidget emitting clean bottom-to-top layer ID order after drag-and-drop."""

    order_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSpacing(2)

    def dropEvent(self, event: QDropEvent) -> None:
        super().dropEvent(event)
        # Visual row 0 is topmost layer (stack[-1]); reverse to get bottom-to-top stack order
        bottom_to_top_ids: list[str] = []
        for row in range(self.count() - 1, -1, -1):
            item = self.item(row)
            if item is not None:
                lid = item.data(Qt.ItemDataRole.UserRole)
                if lid is not None:
                    bottom_to_top_ids.append(str(lid))
        self.order_dropped.emit(bottom_to_top_ids)


class LayerPanel(QFrame):
    """Left panel managing layer stack order, visibility, blend mode, and opacity."""

    layer_selected = Signal(str)
    layer_added = Signal(str)
    layer_removed = Signal(str)
    layer_duplicated = Signal(str)
    layer_order_changed = Signal(list)  # bottom-to-top list of layer IDs
    layer_move_requested = Signal(str, int)  # (layer_id, delta: +1 up / -1 down)
    layer_visibility_changed = Signal(str, bool)
    layer_blend_changed = Signal(str, object)  # (layer_id, BlendMode)
    layer_opacity_changed = Signal(str, float)
    layer_height_contrast_changed = Signal(str, float)
    preset_applied = Signal(object)          # MaterialPreset
    save_preset_requested = Signal()
    preset_deleted = Signal(object)          # MaterialPreset

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("panel", True)
        self.setMinimumWidth(265)

        self._syncing = False
        self._selected_layer_id: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Panel header
        header = QHBoxLayout()
        header.setSpacing(6)
        self.panel_title_lbl = QLabel(tr("panel_layers"))
        self.panel_title_lbl.setProperty("role", "panel-title")
        header.addWidget(self.panel_title_lbl)
        header.addStretch(1)
        self.count_badge = QLabel("0")
        self.count_badge.setProperty("role", "badge")
        header.addWidget(self.count_badge)
        root.addLayout(header)

        # Segmented Tab Switcher: Layers | Presets
        tab_row = QHBoxLayout()
        tab_row.setSpacing(5)
        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)

        self.layers_tab_btn = QPushButton(tr("tab_layers"))
        self.layers_tab_btn.setCheckable(True)
        self.layers_tab_btn.setChecked(True)
        self.layers_tab_btn.setProperty("variant", "mode")
        self.layers_tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.layers_tab_btn.clicked.connect(lambda: self.set_active_tab(0))
        self._tab_group.addButton(self.layers_tab_btn)
        tab_row.addWidget(self.layers_tab_btn, 1)

        self.presets_tab_btn = QPushButton(tr("tab_presets"))
        self.presets_tab_btn.setCheckable(True)
        self.presets_tab_btn.setProperty("variant", "mode")
        self.presets_tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.presets_tab_btn.clicked.connect(lambda: self.set_active_tab(1))
        self._tab_group.addButton(self.presets_tab_btn)
        tab_row.addWidget(self.presets_tab_btn, 1)
        root.addLayout(tab_row)

        self.left_stack = QStackedWidget()

        # Page 0: Layer Stack Page
        layers_page = QWidget()
        layers_page.setStyleSheet(f"background-color: {COLORS['bg_panel']};")
        layers_layout = QVBoxLayout(layers_page)
        layers_layout.setContentsMargins(0, 0, 0, 0)
        layers_layout.setSpacing(8)

        # Add layer controls
        self.add_bar_widget = QWidget()
        self.add_bar_widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        add_row = QHBoxLayout(self.add_bar_widget)
        add_row.setContentsMargins(0, 0, 0, 0)
        add_row.setSpacing(6)
        self.type_combo = QComboBox()
        self._populate_type_combo()
        add_row.addWidget(self.type_combo, 1)

        self.add_btn = QPushButton(tr("btn_add_layer"))
        self.add_btn.setProperty("variant", "primary")
        self.add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_btn.clicked.connect(self._on_add_clicked)
        add_row.addWidget(self.add_btn)
        layers_layout.addWidget(self.add_bar_widget)

        # Reorderable layer list
        self.layer_list = _ReorderableLayerList()
        self.layer_list.currentItemChanged.connect(self._on_current_item_changed)
        self.layer_list.order_dropped.connect(self._on_order_dropped)
        layers_layout.addWidget(self.layer_list, 1)

        # Action toolbar (Up / Down / Duplicate / Delete)
        actions = QHBoxLayout()
        actions.setSpacing(4)

        self.up_btn = QPushButton("▲")
        self.up_btn.setProperty("variant", "tool")
        self.up_btn.setToolTip(tr("tip_up"))
        self.up_btn.clicked.connect(lambda: self._emit_move(+1))
        actions.addWidget(self.up_btn)

        self.down_btn = QPushButton("▼")
        self.down_btn.setProperty("variant", "tool")
        self.down_btn.setToolTip(tr("tip_down"))
        self.down_btn.clicked.connect(lambda: self._emit_move(-1))
        actions.addWidget(self.down_btn)

        self.dup_btn = QPushButton(tr("btn_dup"))
        self.dup_btn.setProperty("variant", "tool")
        self.dup_btn.setToolTip(tr("tip_dup"))
        self.dup_btn.clicked.connect(self._on_duplicate_clicked)
        actions.addWidget(self.dup_btn, 1)

        self.del_btn = QPushButton(tr("btn_del"))
        self.del_btn.setProperty("variant", "danger")
        self.del_btn.setToolTip(tr("tip_del"))
        self.del_btn.clicked.connect(self._on_delete_clicked)
        actions.addWidget(self.del_btn)
        layers_layout.addLayout(actions)

        # Compositing card for selected layer (Blend Mode + Opacity + Height Contrast)
        comp_card = QFrame()
        comp_card.setProperty("card", True)
        comp_layout = QVBoxLayout(comp_card)
        comp_layout.setContentsMargins(10, 8, 10, 10)
        comp_layout.setSpacing(8)

        self.comp_title_lbl = QLabel(tr("sec_compositing"))
        self.comp_title_lbl.setProperty("role", "section-title")
        comp_layout.addWidget(self.comp_title_lbl)

        blend_row = QHBoxLayout()
        blend_row.setSpacing(8)
        self.blend_lbl = QLabel(tr("lbl_blend"))
        self.blend_lbl.setProperty("role", "mono-muted")
        blend_row.addWidget(self.blend_lbl)
        self.blend_combo = QComboBox()
        for mode in BlendMode:
            self.blend_combo.addItem(mode.display_name, mode)
        self.blend_combo.currentIndexChanged.connect(self._on_blend_changed)
        blend_row.addWidget(self.blend_combo, 1)
        comp_layout.addLayout(blend_row)

        op_header = QHBoxLayout()
        self.op_lbl = QLabel(tr("lbl_opacity"))
        self.op_lbl.setProperty("role", "mono-muted")
        op_header.addWidget(self.op_lbl)
        op_header.addStretch(1)
        self.opacity_value_lbl = QLabel("100%")
        self.opacity_value_lbl.setProperty("role", "mono")
        op_header.addWidget(self.opacity_value_lbl)
        comp_layout.addLayout(op_header)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        comp_layout.addWidget(self.opacity_slider)

        # Height contrast (visible only when BlendMode.HEIGHT_BLEND is selected)
        self.height_container = QWidget()
        self.height_container.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        hc_layout = QVBoxLayout(self.height_container)
        hc_layout.setContentsMargins(0, 2, 0, 0)
        hc_layout.setSpacing(4)

        hc_header = QHBoxLayout()
        self.hc_lbl = QLabel(tr("lbl_height_contrast"))
        self.hc_lbl.setProperty("role", "mono-muted")
        hc_header.addWidget(self.hc_lbl)
        hc_header.addStretch(1)
        self.hc_value_lbl = QLabel("0.15")
        self.hc_value_lbl.setProperty("role", "mono")
        hc_header.addWidget(self.hc_value_lbl)
        hc_layout.addLayout(hc_header)

        self.hc_slider = QSlider(Qt.Orientation.Horizontal)
        self.hc_slider.setRange(1, 1000)
        self.hc_slider.setValue(150)
        self.hc_slider.valueChanged.connect(self._on_height_contrast_changed)
        hc_layout.addWidget(self.hc_slider)
        comp_layout.addWidget(self.height_container)
        self.height_container.setVisible(False)

        self.comp_card = comp_card
        layers_layout.addWidget(comp_card)
        self.left_stack.addWidget(layers_page)

        # Page 1: Visual Preset Library Tab
        self.preset_panel = PresetPanel()
        self.preset_panel.preset_applied.connect(self.preset_applied.emit)
        self.preset_panel.save_current_requested.connect(self.save_preset_requested.emit)
        self.preset_panel.preset_deleted.connect(self.preset_deleted.emit)
        self.left_stack.addWidget(self.preset_panel)

        root.addWidget(self.left_stack, 1)

    def _populate_type_combo(self) -> None:
        current_tid = self.type_combo.currentData() if self.type_combo.count() > 0 else None
        self.type_combo.clear()
        for type_id, spec in LAYER_REGISTRY.items():
            prefix = (
                tr("prefix_filter")
                if spec.category == LayerCategory.FILTER
                else tr("prefix_gen")
            )
            self.type_combo.addItem(f"{prefix} {spec.display_name}", type_id)
        if current_tid is not None:
            idx = self.type_combo.findData(current_tid)
            if idx >= 0:
                self.type_combo.setCurrentIndex(idx)

    def retranslate_ui(self) -> None:
        idx = self.left_stack.currentIndex()
        self.panel_title_lbl.setText(tr("panel_presets") if idx == 1 else tr("panel_layers"))
        self.layers_tab_btn.setText(tr("tab_layers"))
        self.presets_tab_btn.setText(tr("tab_presets"))
        self._populate_type_combo()
        self.add_btn.setText(tr("btn_add_layer"))
        self.up_btn.setToolTip(tr("tip_up"))
        self.down_btn.setToolTip(tr("tip_down"))
        self.dup_btn.setText(tr("btn_dup"))
        self.dup_btn.setToolTip(tr("tip_dup"))
        self.del_btn.setText(tr("btn_del"))
        self.del_btn.setToolTip(tr("tip_del"))
        self.comp_title_lbl.setText(tr("sec_compositing"))
        self.blend_lbl.setText(tr("lbl_blend"))
        self.op_lbl.setText(tr("lbl_opacity"))
        self.hc_lbl.setText(tr("lbl_height_contrast"))
        self.preset_panel.retranslate_ui()

    def set_active_tab(self, index: int) -> None:
        idx = 1 if index == 1 else 0
        self.left_stack.setCurrentIndex(idx)
        self.layers_tab_btn.setChecked(idx == 0)
        self.presets_tab_btn.setChecked(idx == 1)
        self.panel_title_lbl.setText(tr("panel_presets") if idx == 1 else tr("panel_layers"))
        if idx == 1 and not self.preset_panel.all_presets():
            self.preset_panel.reload_presets()

    def refresh(self, stack: LayerStack, selected_layer_id: str | None) -> None:
        """Rebuild the visual layer stack list from the model without emitting signals."""
        self._syncing = True
        try:
            self._selected_layer_id = selected_layer_id
            layers = stack.layers
            self.count_badge.setText(str(len(layers)))

            self.layer_list.clear()
            selected_row = -1
            selected_layer: Layer | None = None

            # Display topmost layer (stack[-1]) at visual row 0
            for visual_row, layer in enumerate(reversed(layers)):
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, layer.id)
                item.setSizeHint(QSize(0, 48))
                self.layer_list.addItem(item)

                row_widget = _LayerRowWidget(layer)
                row_widget.visibility_toggled.connect(self._on_row_visibility_toggled)
                self.layer_list.setItemWidget(item, row_widget)

                if layer.id == selected_layer_id:
                    selected_row = visual_row
                    selected_layer = layer

            if selected_row >= 0:
                self.layer_list.setCurrentRow(selected_row)

            self._sync_compositing_controls(selected_layer, len(layers), selected_row)
        finally:
            self._syncing = False

    def update_layer_badge(self, layer: Layer) -> None:
        """Lightweight in-place text update for blend/opacity/name without rebuilding list."""
        for row in range(self.layer_list.count()):
            item = self.layer_list.item(row)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == layer.id:
                widget = self.layer_list.itemWidget(item)
                if isinstance(widget, _LayerRowWidget):
                    widget.name_label.setText(layer.name)
                    widget.meta_label.setText(
                        f"{layer.spec.type_id.upper().replace('_', ' ')} · SEED {layer.seed}"
                    )
                    pct = int(round(layer.opacity * 100))
                    widget.blend_pill.setText(f"{layer.blend_mode.display_name}\n{pct}%")
                break

    def _sync_compositing_controls(
        self,
        layer: Layer | None,
        total_layers: int,
        selected_visual_row: int,
    ) -> None:
        has_sel = layer is not None
        self.comp_card.setEnabled(has_sel)
        self.dup_btn.setEnabled(has_sel)
        self.del_btn.setEnabled(has_sel)
        self.up_btn.setEnabled(has_sel and selected_visual_row > 0)
        self.down_btn.setEnabled(has_sel and 0 <= selected_visual_row < total_layers - 1)

        if layer is None:
            self.height_container.setVisible(False)
            return

        idx = self.blend_combo.findData(layer.blend_mode)
        if idx >= 0:
            self.blend_combo.setCurrentIndex(idx)

        pct = int(round(layer.opacity * 100))
        self.opacity_slider.setValue(pct)
        self.opacity_value_lbl.setText(f"{pct}%")

        is_height = layer.blend_mode == BlendMode.HEIGHT_BLEND
        self.height_container.setVisible(is_height)
        hc_int = max(1, min(1000, int(round(layer.height_contrast * 1000))))
        self.hc_slider.setValue(hc_int)
        self.hc_value_lbl.setText(f"{layer.height_contrast:.2f}")

    def _on_add_clicked(self) -> None:
        type_id = self.type_combo.currentData()
        if type_id:
            self.layer_added.emit(str(type_id))

    def _on_duplicate_clicked(self) -> None:
        if self._selected_layer_id:
            self.layer_duplicated.emit(self._selected_layer_id)

    def _on_delete_clicked(self) -> None:
        if self._selected_layer_id:
            self.layer_removed.emit(self._selected_layer_id)

    def _emit_move(self, delta: int) -> None:
        if self._selected_layer_id:
            self.layer_move_requested.emit(self._selected_layer_id, delta)

    def _on_current_item_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if self._syncing or current is None:
            return
        lid = current.data(Qt.ItemDataRole.UserRole)
        if lid:
            self._selected_layer_id = str(lid)
            self.layer_selected.emit(str(lid))

    def _on_order_dropped(self, bottom_to_top_ids: list[str]) -> None:
        if self._syncing:
            return
        self.layer_order_changed.emit(bottom_to_top_ids)

    def _on_row_visibility_toggled(self, layer_id: str, enabled: bool) -> None:
        if self._syncing:
            return
        self.layer_visibility_changed.emit(layer_id, enabled)

    def _on_blend_changed(self, _index: int) -> None:
        if self._syncing or not self._selected_layer_id:
            return
        mode = self.blend_combo.currentData()
        if isinstance(mode, BlendMode):
            self.height_container.setVisible(mode == BlendMode.HEIGHT_BLEND)
            self.layer_blend_changed.emit(self._selected_layer_id, mode)

    def _on_opacity_changed(self, value: int) -> None:
        self.opacity_value_lbl.setText(f"{value}%")
        if self._syncing or not self._selected_layer_id:
            return
        self.layer_opacity_changed.emit(self._selected_layer_id, value / 100.0)

    def _on_height_contrast_changed(self, value: int) -> None:
        val = value / 1000.0
        self.hc_value_lbl.setText(f"{val:.2f}")
        if self._syncing or not self._selected_layer_id:
            return
        self.layer_height_contrast_changed.emit(self._selected_layer_id, val)
