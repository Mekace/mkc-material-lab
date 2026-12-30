"""Batch Seed Variation Export Dialog for MKC's Material Lab."""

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
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.engine import ComputeEngine
from core.layer import LayerStack
from core.pbr import PBRSettings
from exporters.batch import BatchExportResult, BatchSeedConfig
from exporters.formats import ExportFormat
from exporters.packer import PACKER_PRESETS
from ui.export_dialog import EXPORT_RESOLUTIONS
from ui.export_worker import ExportJobKind, ExportWorker
from ui.i18n import tr, tr_pack_preset_name
from ui.theme import COLORS


class BatchSeedDialog(QDialog):
    """Generate N seed variations of the current layer stack in a single click."""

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
        self.setWindowTitle(tr("dlg_batch_title"))
        self.setMinimumSize(560, 460)
        self.resize(600, 500)

        self._engine = engine
        self._stack = stack
        self._pbr_settings = pbr_settings
        self._worker: ExportWorker | None = None
        self._last_error: str | None = None
        self._was_cancelled: bool = False
        self.last_result: BatchExportResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel(tr("dlg_batch_hdr"))
        title.setProperty("role", "panel-title")
        hdr.addWidget(title)
        hdr.addStretch(1)
        badge = QLabel(f"{len(stack)} {tr('tab_layers').upper()}")
        badge.setProperty("role", "badge")
        hdr.addWidget(badge)
        root.addLayout(hdr)

        # Target folder & name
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

        browse = QPushButton(tr("btn_choose_dir"))
        browse.setProperty("variant", "tool")
        browse.setCursor(Qt.CursorShape.PointingHandCursor)
        browse.clicked.connect(self._browse_dir)
        dl.addWidget(browse, 0, 2)

        lbl_name = QLabel(tr("lbl_base_name"))
        lbl_name.setProperty("role", "mono-muted")
        dl.addWidget(lbl_name, 1, 0)

        self.name_edit = QLineEdit(base_name)
        self.name_edit.textChanged.connect(self._update_preview_text)
        dl.addWidget(self.name_edit, 1, 1, 1, 2)
        root.addWidget(dest_card)

        # Seed variation parameters
        seed_card = QFrame()
        seed_card.setProperty("card", True)
        sl = QGridLayout(seed_card)
        sl.setContentsMargins(12, 10, 12, 10)
        sl.setSpacing(8)

        lbl_cnt = QLabel(tr("lbl_var_count"))
        lbl_cnt.setProperty("role", "mono-muted")
        sl.addWidget(lbl_cnt, 0, 0)

        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 200)
        self.count_spin.setValue(10)
        self.count_spin.valueChanged.connect(self._update_preview_text)
        sl.addWidget(self.count_spin, 0, 1)

        lbl_start = QLabel(tr("lbl_start_seed"))
        lbl_start.setProperty("role", "mono-muted")
        sl.addWidget(lbl_start, 0, 2)

        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 999999)
        self.start_spin.setValue(0)
        self.start_spin.valueChanged.connect(self._update_preview_text)
        sl.addWidget(self.start_spin, 0, 3)

        lbl_step = QLabel(tr("lbl_seed_step"))
        lbl_step.setProperty("role", "mono-muted")
        sl.addWidget(lbl_step, 1, 0)

        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, 10000)
        self.step_spin.setValue(1)
        self.step_spin.valueChanged.connect(self._update_preview_text)
        sl.addWidget(self.step_spin, 1, 1)

        lbl_preset = QLabel(tr("lbl_pack_preset"))
        lbl_preset.setProperty("role", "mono-muted")
        sl.addWidget(lbl_preset, 2, 0)

        self.preset_combo = QComboBox()
        for pid, preset in PACKER_PRESETS.items():
            if pid == "custom_packed":
                continue
            self.preset_combo.addItem(tr_pack_preset_name(pid, preset.name), pid)
        # Default to single composite RGBA overlay for fast batch seed previews
        default_idx = self.preset_combo.findData("graphic_overlay")
        if default_idx >= 0:
            self.preset_combo.setCurrentIndex(default_idx)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        sl.addWidget(self.preset_combo, 2, 1, 1, 3)

        lbl_fmt = QLabel(tr("lbl_format"))
        lbl_fmt.setProperty("role", "mono-muted")
        sl.addWidget(lbl_fmt, 3, 0)

        self.format_combo = QComboBox()
        for fmt in ExportFormat:
            self.format_combo.addItem(fmt.display_name, fmt.value)
        self.format_combo.currentIndexChanged.connect(self._update_preview_text)
        sl.addWidget(self.format_combo, 3, 1)

        lbl_res = QLabel(tr("lbl_resolution"))
        lbl_res.setProperty("role", "mono-muted")
        sl.addWidget(lbl_res, 3, 2)

        self.res_combo = QComboBox()
        for label, size in EXPORT_RESOLUTIONS:
            if size is None:
                label = tr("res_project", w=stack.resolution[0], h=stack.resolution[1])
            self.res_combo.addItem(label, size)
        sl.addWidget(self.res_combo, 3, 3)

        self.subfolder_cb = QCheckBox(tr("chk_subfolder"))
        self.subfolder_cb.setChecked(False)
        self.subfolder_cb.toggled.connect(self._update_preview_text)
        sl.addWidget(self.subfolder_cb, 4, 0, 1, 4)

        root.addWidget(seed_card)

        # Filename preview & progress bar
        self.preview_lbl = QLabel("")
        self.preview_lbl.setProperty("role", "mono-muted")
        self.preview_lbl.setWordWrap(True)
        root.addWidget(self.preview_lbl)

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

        self.status_lbl = QLabel(tr("batch_ready"))
        self.status_lbl.setProperty("role", "mono-muted")
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        root.addStretch(1)

        footer = QHBoxLayout()
        footer.addStretch(1)

        self.cancel_btn = QPushButton(tr("btn_cancel"))
        self.cancel_btn.setProperty("variant", "danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.clicked.connect(self.cancel_export)
        footer.addWidget(self.cancel_btn)

        close_btn = QPushButton(tr("btn_close"))
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.reject)
        footer.addWidget(close_btn)

        self.run_btn = QPushButton(tr("btn_run_batch"))
        self.run_btn.setProperty("variant", "primary")
        self.run_btn.setMinimumWidth(160)
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.clicked.connect(self._on_run_clicked)
        footer.addWidget(self.run_btn)
        root.addLayout(footer)

        self._update_preview_text()

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Toplu Çıktı Klasörü Seç",
            self.dir_edit.text(),
        )
        if chosen:
            self.dir_edit.setText(chosen)

    def _on_preset_changed(self, _idx: int) -> None:
        pid = str(self.preset_combo.currentData())
        preset = PACKER_PRESETS[pid]
        # Auto-enable per-variation subfolders when exporting multi-map PBR sets
        self.subfolder_cb.setChecked(len(preset.maps) > 1)
        self._update_preview_text()

    def _update_preview_text(self) -> None:
        pid = str(self.preset_combo.currentData())
        preset = PACKER_PRESETS[pid]
        fmt = ExportFormat(self.format_combo.currentData())
        count = self.count_spin.value()
        start = self.start_spin.value()
        step = self.step_spin.value()
        base = self.name_edit.text().strip() or "material"
        suffix = preset.maps[0].suffix
        last_seed = start + (count - 1) * step
        w = max(2, len(str(count)))

        if self.subfolder_cb.isChecked():
            first = f"v{1:0{w}d}_s{start}/{base}{suffix}{fmt.extension}"
            last = f"v{count:0{w}d}_s{last_seed}/{base}{suffix}{fmt.extension}"
        else:
            first = f"{base}_v{1:0{w}d}_s{start}{suffix}{fmt.extension}"
            last = f"{base}_v{count:0{w}d}_s{last_seed}{suffix}{fmt.extension}"

        total_files = count * len(preset.maps)
        self.preview_lbl.setText(
            tr("batch_preview", total=total_files, first=first, last=last)
        )

    def build_config(self) -> BatchSeedConfig:
        selected_res = self.res_combo.currentData()
        resolution = self._stack.resolution if selected_res is None else selected_res
        return BatchSeedConfig(
            output_dir=Path(self.dir_edit.text().strip() or "."),
            base_name=self.name_edit.text().strip() or "material",
            count=self.count_spin.value(),
            start_seed_offset=self.start_spin.value(),
            seed_step=self.step_spin.value(),
            resolution=resolution,
            export_format=ExportFormat(self.format_combo.currentData()),
            preset_id=str(self.preset_combo.currentData()),
            subfolder_per_variation=self.subfolder_cb.isChecked(),
        )

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    @property
    def was_cancelled(self) -> bool:
        return self._was_cancelled

    def _set_running_ui(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def start_batch_async(self, *, show_error_box: bool = True) -> ExportWorker:
        """Launch Batch Seed export on a dedicated QThread with its own EGL context."""
        if self.is_running:
            assert self._worker is not None
            return self._worker

        config = self.build_config()
        self._last_error = None
        self._was_cancelled = False
        self.last_result = None
        self.progress.setRange(0, config.count)
        self.progress.setValue(0)
        self.status_lbl.setStyleSheet(
            f"color: {COLORS['text_secondary']}; background: transparent;"
        )
        self.status_lbl.setText(f"Arka plan GPU işçisi başlatılıyor (0/{config.count})...")
        self._set_running_ui(True)

        worker = ExportWorker(
            ExportJobKind.BATCH_SEED,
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
            self.status_lbl.setStyleSheet(
                f"color: {COLORS['accent_amber']}; background: transparent;"
            )
            self.status_lbl.setText("İptal ediliyor — mevcut varyasyonun bitmesi bekleniyor...")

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
        self.status_lbl.setText(message)

    def _on_worker_succeeded(self, result: BatchExportResult) -> None:
        self.last_result = result
        self.progress.setRange(0, max(1, result.variation_count))
        self.progress.setValue(result.variation_count)
        self.status_lbl.setStyleSheet(
            f"color: {COLORS['status_ok']}; background: transparent;"
        )
        self.status_lbl.setText(
            tr(
                "batch_done",
                count=result.variation_count,
                files=len(result.files),
                ms=result.elapsed_ms,
                out=result.output_dir,
            )
        )

    def _on_worker_cancelled(self, message: str) -> None:
        self._was_cancelled = True
        self.status_lbl.setStyleSheet(
            f"color: {COLORS['accent_amber']}; background: transparent;"
        )
        self.status_lbl.setText(message)

    def _on_worker_failed(self, message: str, *, show_box: bool = True) -> None:
        self._last_error = message
        self.status_lbl.setStyleSheet(
            f"color: {COLORS['danger_hover']}; background: transparent;"
        )
        self.status_lbl.setText(f"Hata: {message}")
        if show_box:
            QMessageBox.critical(self, "Toplu Varyasyon Hatası", message)

    def _on_worker_finished(self) -> None:
        self._set_running_ui(False)

    def run_batch(self) -> BatchExportResult:
        self.start_batch_async(show_error_box=False)
        self.wait_for_finished()
        if self._last_error is not None:
            raise RuntimeError(self._last_error)
        if self.last_result is None:
            raise RuntimeError("Toplu varyasyon iptal edildi veya sonuç üretemedi.")
        return self.last_result

    def _on_run_clicked(self) -> None:
        self.start_batch_async(show_error_box=True)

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
