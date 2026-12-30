"""Right Panel: Tabbed Dynamic Layer Schema Inspector, PBR Derivation Controls, and Export."""

from __future__ import annotations

import random
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.custom_glsl import CustomShaderStatus
from core.layer import Layer
from core.pbr import PBRChannel, PBRSettings
from core.schema import ParamSpec, ParamType
from ui.i18n import tr
from ui.theme import COLORS


STANDARD_RESOLUTIONS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("16 × 16 (Pixel Art)", (16, 16)),
    ("32 × 32 (Pixel Art)", (32, 32)),
    ("64 × 64 (Pixel Art)", (64, 64)),
    ("128 × 128 (Pixel Art)", (128, 128)),
    ("256 × 256", (256, 256)),
    ("512 × 512", (512, 512)),
    ("1024 × 1024 (1K)", (1024, 1024)),
    ("2048 × 2048 (2K)", (2048, 2048)),
    ("4096 × 4096 (4K)", (4096, 4096)),
)


class _FloatParamControl(QWidget):
    """Precision float slider + synced QDoubleSpinBox generated from ParamSpec."""

    value_changed = Signal(str, float)
    _SLIDER_STEPS = 1000

    def __init__(self, spec: ParamSpec, value: float, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spec = spec
        self._min = float(spec.min_value if spec.min_value is not None else 0.0)
        self._max = float(spec.max_value if spec.max_value is not None else 1.0)
        self._step = float(spec.step if spec.step is not None else 0.01)
        self._syncing = False
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(48)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 4)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.title_label = QLabel(spec.label)
        self.title_label.setProperty("role", "mono-muted")
        if spec.description:
            self.title_label.setToolTip(spec.description)
        top.addWidget(self.title_label, 1)

        self.spin = QDoubleSpinBox()
        self.spin.setRange(self._min, self._max)
        self.spin.setSingleStep(self._step)
        decimals = 0 if self._step >= 1.0 else (1 if self._step >= 0.1 else 2)
        self.spin.setDecimals(max(2, decimals))
        self.spin.setFixedWidth(78)
        self.spin.setValue(float(value))
        self.spin.valueChanged.connect(self._on_spin_changed)
        top.addWidget(self.spin)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self._SLIDER_STEPS)
        self.slider.setValue(self._to_slider(float(value)))
        if spec.description:
            self.slider.setToolTip(spec.description)
        self.slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.slider)

    def set_value(self, value: float) -> None:
        self._syncing = True
        try:
            v = max(self._min, min(self._max, float(value)))
            self.spin.setValue(v)
            self.slider.setValue(self._to_slider(v))
        finally:
            self._syncing = False

    def _to_slider(self, val: float) -> int:
        span = max(self._max - self._min, 1e-6)
        t = max(0.0, min(1.0, (val - self._min) / span))
        return int(round(t * self._SLIDER_STEPS))

    def _from_slider(self, pos: int) -> float:
        t = pos / float(self._SLIDER_STEPS)
        raw = self._min + t * (self._max - self._min)
        if self._step >= 0.01:
            snapped = round(raw / self._step) * self._step
            return max(self._min, min(self._max, round(snapped, 4)))
        return round(raw, 4)

    def _on_slider_changed(self, pos: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            val = self._from_slider(pos)
            self.spin.setValue(val)
            self.value_changed.emit(self._spec.name, val)
        finally:
            self._syncing = False

    def _on_spin_changed(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.slider.setValue(self._to_slider(val))
            self.value_changed.emit(self._spec.name, float(val))
        finally:
            self._syncing = False


class _IntParamControl(QWidget):
    """Integer slider + synced QSpinBox generated from ParamSpec."""

    value_changed = Signal(str, int)

    def __init__(self, spec: ParamSpec, value: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spec = spec
        self._min = int(spec.min_value if spec.min_value is not None else 0)
        self._max = int(spec.max_value if spec.max_value is not None else 100)
        self._syncing = False
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(48)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 4)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.title_label = QLabel(spec.label)
        self.title_label.setProperty("role", "mono-muted")
        if spec.description:
            self.title_label.setToolTip(spec.description)
        top.addWidget(self.title_label, 1)

        self.spin = QSpinBox()
        self.spin.setRange(self._min, self._max)
        self.spin.setSingleStep(int(spec.step or 1))
        self.spin.setFixedWidth(78)
        self.spin.setValue(int(value))
        self.spin.valueChanged.connect(self._on_spin_changed)
        top.addWidget(self.spin)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(self._min, self._max)
        self.slider.setValue(int(value))
        self.slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.slider)

    def _on_slider_changed(self, val: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.spin.setValue(val)
            self.value_changed.emit(self._spec.name, int(val))
        finally:
            self._syncing = False

    def _on_spin_changed(self, val: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.slider.setValue(val)
            self.value_changed.emit(self._spec.name, int(val))
        finally:
            self._syncing = False


class _ColorParamControl(QWidget):
    """Color swatch button + hex readout backed by QColorDialog."""

    value_changed = Signal(str, object)

    def __init__(
        self,
        spec: ParamSpec,
        value: tuple[float, ...],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._spec = spec
        self._has_alpha = len(value) == 4
        self._color = QColor.fromRgbF(
            float(value[0]),
            float(value[1]),
            float(value[2]),
            float(value[3]) if self._has_alpha else 1.0,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(30)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        self.title_label = QLabel(spec.label)
        self.title_label.setProperty("role", "mono-muted")
        layout.addWidget(self.title_label, 1)

        self.hex_label = QLabel(self._color.name().upper())
        self.hex_label.setProperty("role", "mono")
        layout.addWidget(self.hex_label)

        self.swatch_btn = QPushButton()
        self.swatch_btn.setFixedSize(36, 22)
        self.swatch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._refresh_swatch()
        self.swatch_btn.clicked.connect(self._pick_color)
        layout.addWidget(self.swatch_btn)

    def set_rgb(self, rgb: tuple[float, ...]) -> None:
        self._color = QColor.fromRgbF(
            float(rgb[0]),
            float(rgb[1]),
            float(rgb[2]),
            float(rgb[3]) if len(rgb) == 4 else 1.0,
        )
        self._refresh_swatch()

    def _refresh_swatch(self) -> None:
        self.hex_label.setText(self._color.name().upper())
        self.swatch_btn.setStyleSheet(
            f"background-color: {self._color.name()}; "
            f"border: 1px solid {COLORS['border_strong']}; border-radius: 3px;"
        )

    def _pick_color(self) -> None:
        options = (
            QColorDialog.ColorDialogOption.ShowAlphaChannel
            if self._has_alpha
            else QColorDialog.ColorDialogOption(0)
        )
        chosen = QColorDialog.getColor(self._color, self, self._spec.label, options)
        if not chosen.isValid():
            return
        self._color = chosen
        self._refresh_swatch()
        rgba = (chosen.redF(), chosen.greenF(), chosen.blueF(), chosen.alphaF())
        self.value_changed.emit(self._spec.name, rgba if self._has_alpha else rgba[:3])


class _PathParamControl(QWidget):
    """Local file selector control for external images, SVGs, or shaders."""

    value_changed = Signal(str, str)

    def __init__(self, spec: ParamSpec, value: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spec = spec
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(54)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 4)
        layout.setSpacing(4)

        label = QLabel(spec.label)
        label.setProperty("role", "mono-muted")
        if spec.description:
            label.setToolTip(spec.description)
        layout.addWidget(label)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.edit = QLineEdit(str(value))
        self.edit.setMinimumWidth(0)
        self.edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if "palette" in spec.name:
            self.edit.setPlaceholderText(tr("ph_palette"))
        elif "svg" in spec.name:
            self.edit.setPlaceholderText(tr("ph_svg"))
        elif "shader" in spec.name:
            self.edit.setPlaceholderText(tr("ph_shader"))
        else:
            self.edit.setPlaceholderText(tr("ph_file"))
        self.edit.editingFinished.connect(
            lambda: self.value_changed.emit(self._spec.name, self.edit.text())
        )
        row.addWidget(self.edit, 1)

        browse = QPushButton(tr("btn_browse"))
        browse.setProperty("variant", "tool")
        browse.setCursor(Qt.CursorShape.PointingHandCursor)
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        layout.addLayout(row)

    def _browse(self) -> None:
        if "palette" in self._spec.name:
            file_filter = "Lospec Paletleri (*.hex *.gpl *.pal);;Tüm Dosyalar (*)"
        elif "svg" in self._spec.name:
            file_filter = "SVG Vektör Dosyaları (*.svg);;Tüm Dosyalar (*)"
        elif "shader" in self._spec.name:
            file_filter = "GLSL Fragment Shader (*.frag *.glsl);;Tüm Dosyalar (*)"
        elif "image" in self._spec.name:
            file_filter = "Görseller (*.png *.jpg *.jpeg *.tga *.tif *.tiff *.webp *.bmp);;Tüm Dosyalar (*)"
        else:
            file_filter = "Tüm Dosyalar (*)"
        path, _ = QFileDialog.getOpenFileName(self, self._spec.label, "", file_filter)
        if path:
            self.edit.setText(path)
            self.value_changed.emit(self._spec.name, path)


class _PBRSettingsEditor(QWidget):
    """Live PBR derivation parameter editor (Normal, Roughness, Metallic, AO, Albedo)."""

    settings_changed = Signal(object)  # PBRSettings

    def __init__(self, settings: PBRSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = PBRSettings.from_dict(settings.to_dict())
        self._syncing = False
        self.setStyleSheet(f"background-color: {COLORS['bg_panel']};")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 4, 0)
        root.setSpacing(8)

        # Normal Map Card
        normal_card = QFrame()
        normal_card.setProperty("card", True)
        nl = QVBoxLayout(normal_card)
        nl.setContentsMargins(10, 8, 10, 10)
        nl.setSpacing(6)

        nh = QHBoxLayout()
        self.nt_lbl = QLabel(tr("pbr_sec_normal"))
        self.nt_lbl.setProperty("role", "section-title")
        nh.addWidget(self.nt_lbl)
        nh.addStretch(1)
        self.pbr_reset_btn = QPushButton(tr("btn_reset"))
        self.pbr_reset_btn.setProperty("variant", "tool")
        self.pbr_reset_btn.clicked.connect(self._reset_defaults)
        nh.addWidget(self.pbr_reset_btn)
        nl.addLayout(nh)

        self.normal_strength = _FloatParamControl(
            ParamSpec("normal_strength", tr("pbr_normal_strength"), ParamType.FLOAT, 3.0, 0.0, 15.0, 0.1),
            self._settings.normal_strength,
        )
        self.normal_strength.value_changed.connect(self._on_field_changed)
        nl.addWidget(self.normal_strength)

        kern_row = QHBoxLayout()
        self.kern_lbl = QLabel(tr("pbr_operator"))
        self.kern_lbl.setProperty("role", "mono-muted")
        kern_row.addWidget(self.kern_lbl)
        self.normal_kernel = QComboBox()
        self.normal_kernel.addItem(tr("pbr_sobel"), 0)
        self.normal_kernel.addItem(tr("pbr_scharr"), 1)
        self.normal_kernel.setCurrentIndex(self._settings.normal_kernel)
        self.normal_kernel.currentIndexChanged.connect(
            lambda idx: self._on_field_changed("normal_kernel", idx)
        )
        kern_row.addWidget(self.normal_kernel, 1)
        nl.addLayout(kern_row)

        self.normal_flip_y = QCheckBox(tr("pbr_flip_y"))
        self.normal_flip_y.setChecked(self._settings.normal_flip_y)
        self.normal_flip_y.toggled.connect(lambda v: self._on_field_changed("normal_flip_y", v))
        nl.addWidget(self.normal_flip_y)
        root.addWidget(normal_card)

        # Roughness & Metallic Card
        rm_card = QFrame()
        rm_card.setProperty("card", True)
        rml = QVBoxLayout(rm_card)
        rml.setContentsMargins(10, 8, 10, 10)
        rml.setSpacing(6)

        self.rmt_lbl = QLabel(tr("pbr_sec_rm"))
        self.rmt_lbl.setProperty("role", "section-title")
        rml.addWidget(self.rmt_lbl)

        self.roughness_base = _FloatParamControl(
            ParamSpec("roughness_base", tr("pbr_rough_base"), ParamType.FLOAT, 0.55, 0.0, 1.0, 0.01),
            self._settings.roughness_base,
        )
        self.roughness_base.value_changed.connect(self._on_field_changed)
        rml.addWidget(self.roughness_base)

        self.roughness_contrast = _FloatParamControl(
            ParamSpec("roughness_contrast", tr("pbr_rough_contrast"), ParamType.FLOAT, 1.0, 0.0, 3.0, 0.05),
            self._settings.roughness_contrast,
        )
        self.roughness_contrast.value_changed.connect(self._on_field_changed)
        rml.addWidget(self.roughness_contrast)

        self.roughness_min = _FloatParamControl(
            ParamSpec("roughness_min", tr("pbr_rough_min"), ParamType.FLOAT, 0.08, 0.0, 1.0, 0.01),
            self._settings.roughness_min,
        )
        self.roughness_min.value_changed.connect(self._on_field_changed)
        rml.addWidget(self.roughness_min)

        self.roughness_max = _FloatParamControl(
            ParamSpec("roughness_max", tr("pbr_rough_max"), ParamType.FLOAT, 0.95, 0.0, 1.0, 0.01),
            self._settings.roughness_max,
        )
        self.roughness_max.value_changed.connect(self._on_field_changed)
        rml.addWidget(self.roughness_max)

        self.roughness_invert = QCheckBox(tr("pbr_rough_invert"))
        self.roughness_invert.setChecked(self._settings.roughness_invert)
        self.roughness_invert.toggled.connect(
            lambda v: self._on_field_changed("roughness_invert", v)
        )
        rml.addWidget(self.roughness_invert)

        self.metallic = _FloatParamControl(
            ParamSpec("metallic", tr("pbr_metallic"), ParamType.FLOAT, 0.0, 0.0, 1.0, 0.01),
            self._settings.metallic,
        )
        self.metallic.value_changed.connect(self._on_field_changed)
        rml.addWidget(self.metallic)
        root.addWidget(rm_card)

        # Ambient Occlusion Card
        ao_card = QFrame()
        ao_card.setProperty("card", True)
        aol = QVBoxLayout(ao_card)
        aol.setContentsMargins(10, 8, 10, 10)
        aol.setSpacing(6)

        self.aot_lbl = QLabel(tr("pbr_sec_ao"))
        self.aot_lbl.setProperty("role", "section-title")
        aol.addWidget(self.aot_lbl)

        self.ao_radius = _FloatParamControl(
            ParamSpec("ao_radius", tr("pbr_ao_radius"), ParamType.FLOAT, 14.0, 1.0, 48.0, 1.0),
            self._settings.ao_radius,
        )
        self.ao_radius.value_changed.connect(self._on_field_changed)
        aol.addWidget(self.ao_radius)

        self.ao_strength = _FloatParamControl(
            ParamSpec("ao_strength", tr("pbr_ao_strength"), ParamType.FLOAT, 1.35, 0.0, 4.0, 0.05),
            self._settings.ao_strength,
        )
        self.ao_strength.value_changed.connect(self._on_field_changed)
        aol.addWidget(self.ao_strength)

        self.ao_bias = _FloatParamControl(
            ParamSpec("ao_bias", tr("pbr_ao_bias"), ParamType.FLOAT, 0.02, 0.0, 0.25, 0.01),
            self._settings.ao_bias,
        )
        self.ao_bias.value_changed.connect(self._on_field_changed)
        aol.addWidget(self.ao_bias)
        root.addWidget(ao_card)

        # Albedo Tint Card
        alb_card = QFrame()
        alb_card.setProperty("card", True)
        albl = QVBoxLayout(alb_card)
        albl.setContentsMargins(10, 8, 10, 10)
        albl.setSpacing(6)

        self.albt_lbl = QLabel(tr("pbr_sec_albedo"))
        self.albt_lbl.setProperty("role", "section-title")
        albl.addWidget(self.albt_lbl)

        self.albedo_tint_strength = _FloatParamControl(
            ParamSpec("albedo_tint_strength", tr("pbr_tint_strength"), ParamType.FLOAT, 0.0, 0.0, 1.0, 0.02),
            self._settings.albedo_tint_strength,
        )
        self.albedo_tint_strength.value_changed.connect(self._on_field_changed)
        albl.addWidget(self.albedo_tint_strength)

        self.albedo_color_dark = _ColorParamControl(
            ParamSpec("albedo_color_dark", tr("pbr_dark_tone"), ParamType.COLOR, self._settings.albedo_color_dark),
            self._settings.albedo_color_dark,
        )
        self.albedo_color_dark.value_changed.connect(self._on_field_changed)
        albl.addWidget(self.albedo_color_dark)

        self.albedo_color_light = _ColorParamControl(
            ParamSpec("albedo_color_light", tr("pbr_light_tone"), ParamType.COLOR, self._settings.albedo_color_light),
            self._settings.albedo_color_light,
        )
        self.albedo_color_light.value_changed.connect(self._on_field_changed)
        albl.addWidget(self.albedo_color_light)

        root.addWidget(alb_card)
        root.addStretch(1)

    def retranslate_ui(self) -> None:
        self.nt_lbl.setText(tr("pbr_sec_normal"))
        self.pbr_reset_btn.setText(tr("btn_reset"))
        self.normal_strength.title_label.setText(tr("pbr_normal_strength"))
        self.kern_lbl.setText(tr("pbr_operator"))
        self.normal_kernel.setItemText(0, tr("pbr_sobel"))
        self.normal_kernel.setItemText(1, tr("pbr_scharr"))
        self.normal_flip_y.setText(tr("pbr_flip_y"))
        self.rmt_lbl.setText(tr("pbr_sec_rm"))
        self.roughness_base.title_label.setText(tr("pbr_rough_base"))
        self.roughness_contrast.title_label.setText(tr("pbr_rough_contrast"))
        self.roughness_min.title_label.setText(tr("pbr_rough_min"))
        self.roughness_max.title_label.setText(tr("pbr_rough_max"))
        self.roughness_invert.setText(tr("pbr_rough_invert"))
        self.metallic.title_label.setText(tr("pbr_metallic"))
        self.aot_lbl.setText(tr("pbr_sec_ao"))
        self.ao_radius.title_label.setText(tr("pbr_ao_radius"))
        self.ao_strength.title_label.setText(tr("pbr_ao_strength"))
        self.ao_bias.title_label.setText(tr("pbr_ao_bias"))
        self.albt_lbl.setText(tr("pbr_sec_albedo"))
        self.albedo_tint_strength.title_label.setText(tr("pbr_tint_strength"))
        self.albedo_color_dark.title_label.setText(tr("pbr_dark_tone"))
        self.albedo_color_light.title_label.setText(tr("pbr_light_tone"))

    def set_settings(self, settings: PBRSettings) -> None:
        self._syncing = True
        try:
            self._settings = PBRSettings.from_dict(settings.to_dict())
            self.normal_strength.set_value(self._settings.normal_strength)
            self.normal_kernel.setCurrentIndex(self._settings.normal_kernel)
            self.normal_flip_y.setChecked(self._settings.normal_flip_y)
            self.roughness_base.set_value(self._settings.roughness_base)
            self.roughness_contrast.set_value(self._settings.roughness_contrast)
            self.roughness_min.set_value(self._settings.roughness_min)
            self.roughness_max.set_value(self._settings.roughness_max)
            self.roughness_invert.setChecked(self._settings.roughness_invert)
            self.metallic.set_value(self._settings.metallic)
            self.ao_radius.set_value(self._settings.ao_radius)
            self.ao_strength.set_value(self._settings.ao_strength)
            self.ao_bias.set_value(self._settings.ao_bias)
            self.albedo_tint_strength.set_value(self._settings.albedo_tint_strength)
            self.albedo_color_dark.set_rgb(self._settings.albedo_color_dark)
            self.albedo_color_light.set_rgb(self._settings.albedo_color_light)
        finally:
            self._syncing = False

    def _reset_defaults(self) -> None:
        defaults = PBRSettings()
        self.set_settings(defaults)
        self.settings_changed.emit(PBRSettings.from_dict(defaults.to_dict()))

    def _on_field_changed(self, name: str, value: Any) -> None:
        if self._syncing:
            return
        setattr(self._settings, name, value)
        self.settings_changed.emit(PBRSettings.from_dict(self._settings.to_dict()))


class InspectorPanel(QFrame):
    """Right panel: Tabbed Layer Schema Inspector + PBR Derivation + Export settings."""

    param_changed = Signal(str, str, object)            # (layer_id, param_name, value)
    custom_uniform_changed = Signal(str, str, object)   # (layer_id, uniform_name, value)
    custom_shader_reload_requested = Signal(str)        # (layer_id)
    seed_changed = Signal(str, int)                     # (layer_id, seed)
    name_changed = Signal(str, str)            # (layer_id, new_name)
    reset_params_requested = Signal(str)       # (layer_id)
    pbr_settings_changed = Signal(object)      # PBRSettings
    resolution_changed = Signal(int, int)      # (width, height)
    export_dialog_requested = Signal()
    batch_seed_requested = Signal()
    export_png_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("panel", True)
        self.setMinimumWidth(300)

        self._layer_id: str | None = None
        self._syncing = False
        self._param_widgets: dict[str, QWidget] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Panel header + segmented Inspector / PBR tab switcher
        header = QHBoxLayout()
        self.panel_title_lbl = QLabel(tr("panel_inspector"))
        self.panel_title_lbl.setProperty("role", "panel-title")
        header.addWidget(self.panel_title_lbl)
        header.addStretch(1)
        self.type_badge = QLabel("—")
        self.type_badge.setProperty("role", "badge")
        header.addWidget(self.type_badge)
        root.addLayout(header)

        tab_row = QHBoxLayout()
        tab_row.setSpacing(5)
        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)

        self.layer_tab_btn = QPushButton(tr("tab_layer"))
        self.layer_tab_btn.setCheckable(True)
        self.layer_tab_btn.setChecked(True)
        self.layer_tab_btn.setProperty("variant", "mode")
        self.layer_tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.layer_tab_btn.clicked.connect(lambda: self.set_active_tab(0))
        self._tab_group.addButton(self.layer_tab_btn)
        tab_row.addWidget(self.layer_tab_btn, 1)

        self.pbr_tab_btn = QPushButton(tr("tab_pbr"))
        self.pbr_tab_btn.setCheckable(True)
        self.pbr_tab_btn.setProperty("variant", "mode")
        self.pbr_tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pbr_tab_btn.clicked.connect(lambda: self.set_active_tab(1))
        self._tab_group.addButton(self.pbr_tab_btn)
        tab_row.addWidget(self.pbr_tab_btn, 1)
        root.addLayout(tab_row)

        # Stacked Tab Pages (Page 0: Layer Schema Inspector; Page 1: PBR Settings)
        self.tab_stack = QStackedWidget()

        # Page 0: Layer Inspector Scroll
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._content = QWidget()
        self._content.setStyleSheet(f"background-color: {COLORS['bg_panel']};")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self._content_layout.setContentsMargins(0, 0, 4, 0)
        self._content_layout.setSpacing(8)
        self._content_layout.addStretch(1)
        self.scroll.setWidget(self._content)
        self.tab_stack.addWidget(self.scroll)

        # Page 1: PBR Settings Scroll
        pbr_scroll = QScrollArea()
        pbr_scroll.setWidgetResizable(True)
        pbr_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pbr_editor = _PBRSettingsEditor(PBRSettings())
        self.pbr_editor.settings_changed.connect(self.pbr_settings_changed.emit)
        pbr_scroll.setWidget(self.pbr_editor)
        self.tab_stack.addWidget(pbr_scroll)

        root.addWidget(self.tab_stack, 1)

        div = QFrame()
        div.setProperty("divider", True)
        root.addWidget(div)

        # Bottom Export & Output Resolution Card
        self.export_card = QFrame()
        self.export_card.setProperty("card", True)
        exp_layout = QVBoxLayout(self.export_card)
        exp_layout.setContentsMargins(10, 8, 10, 10)
        exp_layout.setSpacing(8)

        self.exp_title_lbl = QLabel(tr("sec_export"))
        self.exp_title_lbl.setProperty("role", "section-title")
        exp_layout.addWidget(self.exp_title_lbl)

        res_row = QHBoxLayout()
        res_row.setSpacing(8)
        self.res_lbl = QLabel(tr("lbl_resolution"))
        self.res_lbl.setProperty("role", "mono-muted")
        res_row.addWidget(self.res_lbl)

        self.res_combo = QComboBox()
        for label, size in STANDARD_RESOLUTIONS:
            self.res_combo.addItem(label, size)
        self.res_combo.setCurrentIndex(5)  # 512x512
        self.res_combo.currentIndexChanged.connect(self._on_resolution_selected)
        res_row.addWidget(self.res_combo, 1)
        exp_layout.addLayout(res_row)

        fmt_row = QHBoxLayout()
        self.fmt_lbl = QLabel(tr("lbl_formats"))
        self.fmt_lbl.setProperty("role", "mono-muted")
        fmt_row.addWidget(self.fmt_lbl)
        fmt_row.addStretch(1)
        self.fmt_badge = QLabel("PNG 8/16 · TGA · TIFF")
        self.fmt_badge.setProperty("role", "badge")
        fmt_row.addWidget(self.fmt_badge)
        exp_layout.addLayout(fmt_row)

        self.export_dialog_btn = QPushButton(tr("btn_export_packer"))
        self.export_dialog_btn.setProperty("variant", "primary")
        self.export_dialog_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_dialog_btn.clicked.connect(self.export_dialog_requested.emit)
        exp_layout.addWidget(self.export_dialog_btn)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)
        self.batch_btn = QPushButton(tr("btn_batch_seed"))
        self.batch_btn.setProperty("variant", "tool")
        self.batch_btn.setToolTip(tr("tip_batch_seed"))
        self.batch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.batch_btn.clicked.connect(self.batch_seed_requested.emit)
        quick_row.addWidget(self.batch_btn, 1)

        self.export_btn = QPushButton(tr("btn_quick_png"))
        self.export_btn.setProperty("variant", "tool")
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_btn.clicked.connect(self.export_png_requested.emit)
        quick_row.addWidget(self.export_btn, 1)
        exp_layout.addLayout(quick_row)

        root.addWidget(self.export_card)
        self._active_channel: PBRChannel = PBRChannel.COMPOSITE

    def retranslate_ui(self) -> None:
        self.panel_title_lbl.setText(tr("panel_inspector"))
        self.layer_tab_btn.setText(tr("tab_layer"))
        self.pbr_tab_btn.setText(tr("tab_pbr"))
        self.exp_title_lbl.setText(tr("sec_export"))
        self.res_lbl.setText(tr("lbl_resolution"))
        self.fmt_lbl.setText(tr("lbl_formats"))
        self.export_dialog_btn.setText(tr("btn_export_packer"))
        self.batch_btn.setText(tr("btn_batch_seed"))
        self.batch_btn.setToolTip(tr("tip_batch_seed"))
        self.set_active_channel(self._active_channel)
        self.pbr_editor.retranslate_ui()

    def set_active_tab(self, index: int) -> None:
        idx = 1 if index == 1 else 0
        self.tab_stack.setCurrentIndex(idx)
        self.layer_tab_btn.setChecked(idx == 0)
        self.pbr_tab_btn.setChecked(idx == 1)

    def set_pbr_settings(self, settings: PBRSettings) -> None:
        self.pbr_editor.set_settings(settings)

    def set_active_channel(self, channel: PBRChannel) -> None:
        self._active_channel = channel
        if channel == PBRChannel.COMPOSITE:
            self.export_btn.setText(tr("btn_quick_png"))
        else:
            self.export_btn.setText(tr("btn_quick_png_ch", channel=channel.label))

    def set_resolution(self, resolution: tuple[int, int]) -> None:
        self._syncing = True
        try:
            idx = self.res_combo.findData(resolution)
            if idx < 0:
                label = f"{resolution[0]} × {resolution[1]}"
                self.res_combo.addItem(label, resolution)
                idx = self.res_combo.count() - 1
            self.res_combo.setCurrentIndex(idx)
        finally:
            self._syncing = False

    def inspect_layer(
        self,
        layer: Layer | None,
        custom_shader_status: CustomShaderStatus | None = None,
    ) -> None:
        """Auto-generate inspector widgets from the selected layer's ParamSpec schema."""
        self._syncing = True
        try:
            self._clear_dynamic_content()
            self._param_widgets.clear()

            if layer is None:
                self._layer_id = None
                self.type_badge.setText("—")
                empty = QLabel(tr("empty_inspector"))
                empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
                empty.setProperty("role", "mono-muted")
                empty.setStyleSheet(
                    f"color: {COLORS['text_muted']}; padding: 28px 12px; background: transparent;"
                )
                self._content_layout.addWidget(empty)
                self._content_layout.addStretch(1)
                return

            self._layer_id = layer.id
            self.type_badge.setText(layer.spec.type_id.upper())

            # Identity + Seed Card
            ident_card = QFrame()
            ident_card.setProperty("card", True)
            ident_layout = QVBoxLayout(ident_card)
            ident_layout.setContentsMargins(10, 8, 10, 10)
            ident_layout.setSpacing(6)

            name_lbl = QLabel(tr("sec_layer_name"))
            name_lbl.setProperty("role", "section-title")
            ident_layout.addWidget(name_lbl)

            self.name_edit = QLineEdit(layer.name)
            self.name_edit.editingFinished.connect(self._on_name_edited)
            ident_layout.addWidget(self.name_edit)

            seed_row = QHBoxLayout()
            seed_row.setSpacing(6)
            seed_lbl = QLabel(tr("lbl_seed"))
            seed_lbl.setProperty("role", "mono-muted")
            seed_row.addWidget(seed_lbl)

            self.seed_spin = QSpinBox()
            self.seed_spin.setRange(0, 999999)
            self.seed_spin.setValue(layer.seed)
            self.seed_spin.valueChanged.connect(self._on_seed_changed)
            seed_row.addWidget(self.seed_spin, 1)

            rand_btn = QPushButton(tr("btn_random"))
            rand_btn.setProperty("variant", "tool")
            rand_btn.setToolTip(tr("tip_random"))
            rand_btn.clicked.connect(self._randomize_seed)
            seed_row.addWidget(rand_btn)
            ident_layout.addLayout(seed_row)

            self._content_layout.addWidget(ident_card)

            # Schema-driven Parameters Card
            params_card = QFrame()
            params_card.setProperty("card", True)
            params_layout = QVBoxLayout(params_card)
            params_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
            params_layout.setContentsMargins(10, 8, 10, 10)
            params_layout.setSpacing(6)

            p_header = QHBoxLayout()
            p_title = QLabel(tr("sec_params"))
            p_title.setProperty("role", "section-title")
            p_header.addWidget(p_title)
            p_header.addStretch(1)

            reset_btn = QPushButton(tr("btn_reset"))
            reset_btn.setProperty("variant", "tool")
            reset_btn.setToolTip(tr("tip_reset_params"))
            reset_btn.clicked.connect(self._on_reset_clicked)
            p_header.addWidget(reset_btn)
            params_layout.addLayout(p_header)

            current_params = layer.params
            for spec in layer.spec.params:
                widget = self._build_param_widget(spec, current_params[spec.name])
                self._param_widgets[spec.name] = widget
                params_layout.addWidget(widget)

            self._content_layout.addWidget(params_card)

            # Phase 6: Custom GLSL Auto-Detected Uniforms + Live Compile Log Card
            if layer.layer_type == "custom_glsl":
                glsl_card = self._build_custom_glsl_card(layer, custom_shader_status)
                self._content_layout.addWidget(glsl_card)

            self._content_layout.addStretch(1)
        finally:
            self._syncing = False

    def _build_custom_glsl_card(
        self,
        layer: Layer,
        status: CustomShaderStatus | None,
    ) -> QFrame:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        title = QLabel(tr("sec_glsl"))
        title.setProperty("role", "section-title")
        hdr.addWidget(title)
        hdr.addStretch(1)

        if status is not None and status.ok:
            st_lbl = QLabel(tr("glsl_ok"))
            st_color = COLORS["status_ok"]
        elif status is not None and status.path:
            st_lbl = QLabel(tr("glsl_err"))
            st_color = COLORS["danger_hover"]
        else:
            st_lbl = QLabel(tr("glsl_idle"))
            st_color = COLORS["text_muted"]
        st_lbl.setProperty("role", "mono")
        st_lbl.setStyleSheet(f"color: {st_color}; font-weight: 700; background: transparent;")
        hdr.addWidget(st_lbl)

        reload_btn = QPushButton(tr("btn_compile"))
        reload_btn.setProperty("variant", "tool")
        reload_btn.setToolTip(tr("tip_compile"))
        reload_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reload_btn.clicked.connect(
            lambda: self._layer_id and self.custom_shader_reload_requested.emit(self._layer_id)
        )
        hdr.addWidget(reload_btn)
        layout.addLayout(hdr)

        if status is not None and status.uniform_specs:
            for spec in status.uniform_specs:
                val = layer.get_custom_uniform(spec.name, spec.default)
                widget = self._build_param_widget(spec, val, custom_uniform=True)
                self._param_widgets[spec.name] = widget
                layout.addWidget(widget)
        else:
            hint = QLabel(tr("glsl_no_uniforms"))
            hint.setProperty("role", "mono-muted")
            hint.setWordWrap(True)
            layout.addWidget(hint)

        log_lbl = QLabel(tr("sec_compile_log"))
        log_lbl.setProperty("role", "section-title")
        layout.addWidget(log_lbl)

        log_box = QPlainTextEdit()
        log_box.setReadOnly(True)
        log_box.setMinimumHeight(86)
        log_box.setMaximumHeight(140)
        log_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        log_text = status.log if status is not None else tr("glsl_not_compiled")
        log_box.setPlainText(log_text)
        border_col = (
            COLORS["danger"]
            if (status is not None and status.path and not status.ok)
            else COLORS["border_subtle"]
        )
        log_box.setStyleSheet(
            f"QPlainTextEdit {{ background-color: {COLORS['bg_input']}; "
            f"color: {COLORS['text_secondary']}; border: 1px solid {border_col}; "
            "border-radius: 4px; font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; "
            "font-size: 10px; padding: 4px; }"
        )
        self.glsl_log_box = log_box
        layout.addWidget(log_box)
        return card

    def get_param_widget(self, param_name: str) -> QWidget | None:
        return self._param_widgets.get(param_name)

    def _build_param_widget(
        self,
        spec: ParamSpec,
        value: Any,
        *,
        custom_uniform: bool = False,
    ) -> QWidget:
        emitter = self._emit_custom_uniform_change if custom_uniform else self._emit_param_change

        if spec.param_type == ParamType.FLOAT:
            ctrl = _FloatParamControl(spec, float(value))
            ctrl.value_changed.connect(emitter)
            return ctrl

        if spec.param_type == ParamType.INT:
            ctrl = _IntParamControl(spec, int(value))
            ctrl.value_changed.connect(emitter)
            return ctrl

        if spec.param_type == ParamType.BOOL:
            cb = QCheckBox(spec.label)
            cb.setChecked(bool(value))
            if spec.description:
                cb.setToolTip(spec.description)
            cb.toggled.connect(lambda checked, n=spec.name: emitter(n, checked))
            return cb

        if spec.param_type == ParamType.ENUM:
            row = QWidget()
            row.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            row.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            row.setMinimumHeight(32)
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 2, 0, 2)
            rl.setSpacing(8)
            lbl = QLabel(spec.label)
            lbl.setProperty("role", "mono-muted")
            if spec.description:
                lbl.setToolTip(spec.description)
            rl.addWidget(lbl)
            combo = QComboBox()
            for idx, choice in enumerate(spec.choices):
                combo.addItem(choice, idx)
            combo.setCurrentIndex(int(value))
            combo.currentIndexChanged.connect(
                lambda idx, n=spec.name: emitter(n, idx)
            )
            rl.addWidget(combo, 1)
            row.combo = combo  # type: ignore[attr-defined]
            return row

        if spec.param_type == ParamType.COLOR:
            ctrl = _ColorParamControl(spec, tuple(value))
            ctrl.value_changed.connect(emitter)
            return ctrl

        if spec.param_type == ParamType.SEED:
            row = QWidget()
            row.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 2, 0, 2)
            rl.setSpacing(6)
            lbl = QLabel(spec.label)
            lbl.setProperty("role", "mono-muted")
            rl.addWidget(lbl)
            spin = QSpinBox()
            spin.setRange(0, 999999)
            spin.setValue(int(value))
            spin.valueChanged.connect(lambda v, n=spec.name: emitter(n, int(v)))
            rl.addWidget(spin, 1)
            return row

        if spec.param_type == ParamType.PATH:
            ctrl = _PathParamControl(spec, str(value))
            ctrl.value_changed.connect(emitter)
            return ctrl

        return QLabel(f"{spec.label}: {value}")

    def _clear_dynamic_content(self) -> None:
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _emit_param_change(self, name: str, value: Any) -> None:
        if self._syncing or not self._layer_id:
            return
        self.param_changed.emit(self._layer_id, name, value)

    def _emit_custom_uniform_change(self, name: str, value: Any) -> None:
        if self._syncing or not self._layer_id:
            return
        self.custom_uniform_changed.emit(self._layer_id, name, value)

    def _on_seed_changed(self, value: int) -> None:
        if self._syncing or not self._layer_id:
            return
        self.seed_changed.emit(self._layer_id, int(value))

    def _randomize_seed(self) -> None:
        if not self._layer_id or not hasattr(self, "seed_spin"):
            return
        self.seed_spin.setValue(random.randint(0, 999999))

    def _on_name_edited(self) -> None:
        if self._syncing or not self._layer_id or not hasattr(self, "name_edit"):
            return
        new_name = self.name_edit.text().strip()
        if new_name:
            self.name_changed.emit(self._layer_id, new_name)

    def _on_reset_clicked(self) -> None:
        if self._layer_id:
            self.reset_params_requested.emit(self._layer_id)

    def _on_resolution_selected(self, _index: int) -> None:
        if self._syncing:
            return
        res = self.res_combo.currentData()
        if isinstance(res, tuple) and len(res) == 2:
            self.resolution_changed.emit(int(res[0]), int(res[1]))
