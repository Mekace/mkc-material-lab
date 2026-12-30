"""Multi-Format & Channel Packer Export Dialog for MKC's Material Lab."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.engine import ComputeEngine
from core.layer import LayerStack
from core.pbr import PBRSettings
from exporters.formats import ExportFormat
from exporters.packer import (
    PACKER_PRESETS,
    ChannelSlot,
    ChannelSource,
    PackedMapSpec,
)
from exporters.pipeline import ExportConfig, ExportResult
from ui.export_worker import ExportJobKind, ExportWorker
from ui.i18n import tr, tr_pack_preset_desc, tr_pack_preset_name
from ui.theme import COLORS


EXPORT_RESOLUTIONS: tuple[tuple[str, tuple[int, int] | None], ...] = (
    ("Proje Çözünürlüğü", None),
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


class ExportDialog(QDialog):
    """MKC-branded Multi-Format (PNG 8/16, TGA, TIFF) & Channel Packer Export Window."""

    def __init__(
        self,
        engine: ComputeEngine,
        stack: LayerStack,
        pbr_settings: PBRSettings,
        *,
        base_name: str = "material",
        default_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("dlg_export_title"))
        self.setMinimumSize(620, 620)
        self.resize(660, 680)

        self._engine = engine
        self._stack = stack
        self._pbr_settings = pbr_settings
        self._map_checkboxes: dict[str, QCheckBox] = {}
        self._worker: ExportWorker | None = None
        self._last_error: str | None = None
        self._was_cancelled: bool = False
        self.last_result: ExportResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        title = QLabel(tr("dlg_export_hdr"))
        title.setProperty("role", "panel-title")
        hdr.addWidget(title)
        hdr.addStretch(1)
        res_badge = QLabel(tr("badge_canvas", w=stack.resolution[0], h=stack.resolution[1]))
        res_badge.setProperty("role", "badge")
        hdr.addWidget(res_badge)
        root.addLayout(hdr)

        # Target folder & file base name card
        dest_card = QFrame()
        dest_card.setProperty("card", True)
        dl = QGridLayout(dest_card)
        dl.setContentsMargins(12, 10, 12, 10)
        dl.setSpacing(8)

        lbl_dir = QLabel(tr("lbl_dest_dir"))
        lbl_dir.setProperty("role", "mono-muted")
        dl.addWidget(lbl_dir, 0, 0)

        self.dir_edit = QLineEdit(str(default_dir or Path.cwd()))
        dl.addWidget(self.dir_edit, 0, 1)

        browse_btn = QPushButton(tr("btn_choose_dir"))
        browse_btn.setProperty("variant", "tool")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.clicked.connect(self._browse_dir)
        dl.addWidget(browse_btn, 0, 2)

        lbl_name = QLabel(tr("lbl_base_name"))
        lbl_name.setProperty("role", "mono-muted")
        dl.addWidget(lbl_name, 1, 0)

        self.name_edit = QLineEdit(base_name)
        self.name_edit.textChanged.connect(self._refresh_preset_maps)
        dl.addWidget(self.name_edit, 1, 1, 1, 2)
        root.addWidget(dest_card)

        # Preset, Format, Resolution, Normal convention card
        cfg_card = QFrame()
        cfg_card.setProperty("card", True)
        cl = QGridLayout(cfg_card)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(8)

        lbl_preset = QLabel(tr("lbl_pack_preset"))
        lbl_preset.setProperty("role", "mono-muted")
        cl.addWidget(lbl_preset, 0, 0)

        self.preset_combo = QComboBox()
        for preset_id, preset in PACKER_PRESETS.items():
            self.preset_combo.addItem(tr_pack_preset_name(preset_id, preset.name), preset_id)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        cl.addWidget(self.preset_combo, 0, 1, 1, 3)

        self.preset_desc_lbl = QLabel("")
        self.preset_desc_lbl.setProperty("role", "mono-muted")
        self.preset_desc_lbl.setWordWrap(True)
        self.preset_desc_lbl.setStyleSheet(
            f"color: {COLORS['text_secondary']}; font-size: 10px; background: transparent;"
        )
        cl.addWidget(self.preset_desc_lbl, 1, 1, 1, 3)

        lbl_fmt = QLabel(tr("lbl_format"))
        lbl_fmt.setProperty("role", "mono-muted")
        cl.addWidget(lbl_fmt, 2, 0)

        self.format_combo = QComboBox()
        for fmt in ExportFormat:
            self.format_combo.addItem(fmt.display_name, fmt.value)
        self.format_combo.currentIndexChanged.connect(self._refresh_preset_maps)
        cl.addWidget(self.format_combo, 2, 1)

        lbl_res = QLabel(tr("lbl_resolution"))
        lbl_res.setProperty("role", "mono-muted")
        cl.addWidget(lbl_res, 2, 2)

        self.res_combo = QComboBox()
        for label, size in EXPORT_RESOLUTIONS:
            if size is None:
                label = tr("res_project", w=stack.resolution[0], h=stack.resolution[1])
            self.res_combo.addItem(label, size)
        cl.addWidget(self.res_combo, 2, 3)

        lbl_norm = QLabel(tr("lbl_normal_dir"))
        lbl_norm.setProperty("role", "mono-muted")
        cl.addWidget(lbl_norm, 3, 0)

        self.normal_conv_combo = QComboBox()
        self.normal_conv_combo.addItem(tr("norm_default"), None)
        self.normal_conv_combo.addItem(tr("norm_opengl"), False)
        self.normal_conv_combo.addItem(tr("norm_directx"), True)
        cl.addWidget(self.normal_conv_combo, 3, 1, 1, 3)

        root.addWidget(cfg_card)

        # Stacked Map Checklist (Page 0) / Custom R-G-B-A Channel Packer (Page 1)
        maps_card = QFrame()
        maps_card.setProperty("card", True)
        ml = QVBoxLayout(maps_card)
        ml.setContentsMargins(12, 10, 12, 10)
        ml.setSpacing(6)

        maps_title = QLabel(tr("sec_map_pack"))
        maps_title.setProperty("role", "section-title")
        ml.addWidget(maps_title)

        self.map_stack = QStackedWidget()

        # Page 0: Preset maps checklist
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._preset_maps_widget = QWidget()
        self._preset_maps_widget.setStyleSheet(f"background-color: {COLORS['bg_surface']};")
        self._preset_maps_layout = QVBoxLayout(self._preset_maps_widget)
        self._preset_maps_layout.setContentsMargins(0, 2, 4, 2)
        self._preset_maps_layout.setSpacing(6)
        scroll.setWidget(self._preset_maps_widget)
        self.map_stack.addWidget(scroll)

        # Page 1: Custom R/G/B/A Channel Packer editor
        custom_widget = QWidget()
        custom_widget.setStyleSheet(f"background-color: {COLORS['bg_surface']};")
        cgl = QGridLayout(custom_widget)
        cgl.setContentsMargins(2, 4, 2, 4)
        cgl.setSpacing(8)

        lbl_suf = QLabel(tr("lbl_suffix"))
        lbl_suf.setProperty("role", "mono-muted")
        cgl.addWidget(lbl_suf, 0, 0)
        self.custom_suffix_edit = QLineEdit("_ORM")
        cgl.addWidget(self.custom_suffix_edit, 0, 1, 1, 2)

        self.custom_channel_combos: list[QComboBox] = []
        self.custom_channel_inverts: list[QCheckBox] = []
        defaults = (
            ChannelSource.AO,
            ChannelSource.ROUGHNESS,
            ChannelSource.METALLIC,
            ChannelSource.HEIGHT,
        )
        labels = (tr("ch_r"), tr("ch_g"), tr("ch_b"), tr("ch_a"))

        for idx, (lbl_txt, default_src) in enumerate(zip(labels, defaults), start=1):
            lbl = QLabel(lbl_txt)
            lbl.setProperty("role", "mono")
            cgl.addWidget(lbl, idx, 0)

            combo = QComboBox()
            for src in ChannelSource:
                combo.addItem(src.label, src.value)
            combo.setCurrentIndex(combo.findData(default_src.value))
            self.custom_channel_combos.append(combo)
            cgl.addWidget(combo, idx, 1)

            inv = QCheckBox(tr("chk_invert"))
            self.custom_channel_inverts.append(inv)
            cgl.addWidget(inv, idx, 2)

        self.custom_use_alpha = QCheckBox(tr("chk_alpha"))
        self.custom_use_alpha.setChecked(False)
        self.custom_use_alpha.toggled.connect(self._on_custom_alpha_toggled)
        cgl.addWidget(self.custom_use_alpha, 5, 0, 1, 3)
        self._on_custom_alpha_toggled(False)
        cgl.setRowStretch(6, 1)

        self.map_stack.addWidget(custom_widget)
        ml.addWidget(self.map_stack, 1)
        root.addWidget(maps_card, 1)

        # Progress bar & live step feedback banner
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setStyleSheet(
            f"QProgressBar {{ background-color: {COLORS['bg_input']}; "
            f"border: 1px solid {COLORS['border_subtle']}; border-radius: 4px; "
            f"height: 18px; text-align: center; color: {COLORS['text_primary']}; }}"
            f"QProgressBar::chunk {{ background-color: {COLORS['accent']}; border-radius: 3px; }}"
        )
        root.addWidget(self.progress)

        self.status_banner = QLabel(tr("export_ready"))
        self.status_banner.setProperty("role", "mono-muted")
        self.status_banner.setWordWrap(True)
        root.addWidget(self.status_banner)

        # Footer buttons
        footer = QHBoxLayout()
        footer.addStretch(1)

        self.cancel_btn = QPushButton(tr("btn_cancel"))
        self.cancel_btn.setProperty("variant", "danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.clicked.connect(self.cancel_export)
        footer.addWidget(self.cancel_btn)

        self.close_btn = QPushButton(tr("btn_close"))
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.reject)
        footer.addWidget(self.close_btn)

        self.export_btn = QPushButton(tr("btn_do_export"))
        self.export_btn.setProperty("variant", "primary")
        self.export_btn.setMinimumWidth(140)
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_btn.clicked.connect(self._on_export_clicked)
        footer.addWidget(self.export_btn)
        root.addLayout(footer)

        self._on_preset_changed(0)

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Dışa Aktarma Klasörü Seç",
            self.dir_edit.text(),
        )
        if chosen:
            self.dir_edit.setText(chosen)

    def _on_custom_alpha_toggled(self, checked: bool) -> None:
        self.custom_channel_combos[3].setEnabled(checked)
        self.custom_channel_inverts[3].setEnabled(checked)

    def _on_preset_changed(self, _index: int) -> None:
        preset_id = str(self.preset_combo.currentData())
        preset = PACKER_PRESETS[preset_id]
        self.preset_desc_lbl.setText(tr_pack_preset_desc(preset_id, preset.description))

        if preset_id == "custom_packed":
            self.map_stack.setCurrentIndex(1)
        else:
            self.map_stack.setCurrentIndex(0)
            self._refresh_preset_maps()

    def _refresh_preset_maps(self) -> None:
        preset_id = str(self.preset_combo.currentData())
        if preset_id == "custom_packed":
            return

        # Clear existing rows
        while self._preset_maps_layout.count():
            item = self._preset_maps_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._map_checkboxes.clear()

        preset = PACKER_PRESETS[preset_id]
        fmt = ExportFormat(self.format_combo.currentData())
        base = self.name_edit.text().strip() or "material"

        for spec in preset.maps:
            row = QFrame()
            row.setObjectName("mapRow")
            row.setStyleSheet(
                f"QFrame#mapRow {{ background-color: {COLORS['bg_input']}; "
                f"border: 1px solid {COLORS['border_subtle']}; border-radius: 4px; }}"
            )
            rl = QHBoxLayout(row)
            rl.setContentsMargins(10, 7, 10, 7)
            rl.setSpacing(10)

            cb = QCheckBox(f"{base}{spec.suffix}{fmt.extension}")
            cb.setChecked(True)
            cb.setStyleSheet("font-weight: 600; border: none; background: transparent;")
            self._map_checkboxes[spec.suffix] = cb
            rl.addWidget(cb, 1)

            summary = QLabel(spec.channel_mapping_summary())
            summary.setProperty("role", "mono-muted")
            summary.setStyleSheet(
                f"color: {COLORS['text_secondary']}; border: none; background: transparent;"
            )
            rl.addWidget(summary)

            self._preset_maps_layout.addWidget(row)

        self._preset_maps_layout.addStretch(1)

    def build_config(self) -> ExportConfig:
        """Assemble an ExportConfig from the current dialog widget state."""
        preset_id = str(self.preset_combo.currentData())
        fmt = ExportFormat(self.format_combo.currentData())
        selected_res = self.res_combo.currentData()
        resolution = self._stack.resolution if selected_res is None else selected_res
        normal_override = self.normal_conv_combo.currentData()

        custom_spec: PackedMapSpec | None = None
        enabled_suffixes: set[str] | None = None

        if preset_id == "custom_packed":
            suffix = self.custom_suffix_edit.text().strip() or "_Packed"
            if not suffix.startswith("_"):
                suffix = f"_{suffix}"
            count = 4 if self.custom_use_alpha.isChecked() else 3
            slots = tuple(
                ChannelSlot(
                    source=ChannelSource(self.custom_channel_combos[i].currentData()),
                    invert=self.custom_channel_inverts[i].isChecked(),
                )
                for i in range(count)
            )
            custom_spec = PackedMapSpec(
                suffix=suffix,
                display_name="Custom Packed Map",
                channels=slots,
            )
        else:
            enabled_suffixes = {
                suf for suf, cb in self._map_checkboxes.items() if cb.isChecked()
            }

        return ExportConfig(
            output_dir=Path(self.dir_edit.text().strip() or "."),
            base_name=self.name_edit.text().strip() or "material",
            resolution=resolution,
            export_format=fmt,
            preset_id=preset_id,
            enabled_suffixes=enabled_suffixes,
            custom_spec=custom_spec,
            normal_flip_y_override=normal_override,
        )

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    @property
    def was_cancelled(self) -> bool:
        return self._was_cancelled

    def _set_running_ui(self, running: bool) -> None:
        self.export_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def start_export_async(self, *, show_error_box: bool = True) -> ExportWorker:
        """Start non-blocking background export on a thread-local EGL context."""
        if self.is_running:
            assert self._worker is not None
            return self._worker

        config = self.build_config()
        self._last_error = None
        self._was_cancelled = False
        self.last_result = None
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_banner.setStyleSheet(
            f"color: {COLORS['text_secondary']}; background: transparent;"
        )
        self.status_banner.setText(tr("export_starting"))
        self._set_running_ui(True)

        worker = ExportWorker(
            ExportJobKind.MATERIAL,
            self._stack.to_dict(),
            self._pbr_settings.to_dict(),
            config,
            parent=self,
        )
        worker.progress_changed.connect(self._on_worker_progress)
        worker.succeeded.connect(self._on_worker_succeeded)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.failed.connect(
            lambda msg, show=show_error_box: self._on_worker_failed(msg, show_box=show)
        )
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()
        return worker

    def cancel_export(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self.cancel_btn.setEnabled(False)
            self.status_banner.setStyleSheet(
                f"color: {COLORS['accent_amber']}; background: transparent;"
            )
            self.status_banner.setText(tr("export_cancelling"))

    def wait_for_finished(self, timeout_ms: int = 30000) -> None:
        if self._worker is None or not self._worker.isRunning():
            return
        loop = QEventLoop(self)
        self._worker.finished.connect(loop.quit)
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(timeout_ms)
        if self._worker.isRunning():
            loop.exec()
        timer.stop()

    def _on_worker_progress(self, current: int, total: int, message: str) -> None:
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(current)
        self.status_banner.setText(message)

    def _on_worker_succeeded(self, result: ExportResult) -> None:
        self.last_result = result
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        total_kb = sum(f.size_bytes for f in result.files) / 1024.0
        names = ", ".join(f.path.name for f in result.files)
        self.status_banner.setStyleSheet(
            f"color: {COLORS['status_ok']}; background: transparent;"
        )
        self.status_banner.setText(
            tr(
                "export_done",
                ms=result.elapsed_ms,
                n=len(result.files),
                kb=total_kb,
                names=names,
            )
        )

    def _on_worker_cancelled(self, message: str) -> None:
        self._was_cancelled = True
        self.status_banner.setStyleSheet(
            f"color: {COLORS['accent_amber']}; background: transparent;"
        )
        self.status_banner.setText(message)

    def _on_worker_failed(self, message: str, *, show_box: bool = True) -> None:
        self._last_error = message
        self.status_banner.setStyleSheet(
            f"color: {COLORS['danger_hover']}; background: transparent;"
        )
        self.status_banner.setText(f"Hata: {message}")
        if show_box:
            QMessageBox.critical(self, "Dışa Aktarma Hatası", message)

    def _on_worker_finished(self) -> None:
        self._set_running_ui(False)

    def run_export(self) -> ExportResult:
        """Run async QThread export and wait cleanly via QEventLoop (used by tests/callers)."""
        self.start_export_async(show_error_box=False)
        self.wait_for_finished()
        if self._last_error is not None:
            raise RuntimeError(self._last_error)
        if self.last_result is None:
            raise RuntimeError("Dışa aktarma iptal edildi veya sonuç üretemedi.")
        return self.last_result

    def _on_export_clicked(self) -> None:
        self.start_export_async(show_error_box=True)

    def reject(self) -> None:
        if self.is_running and self._worker is not None:
            self.cancel_export()
            self._worker.wait(5000)
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.is_running and self._worker is not None:
            self.cancel_export()
            self._worker.wait(5000)
        super().closeEvent(event)
