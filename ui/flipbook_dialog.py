"""Flipbook / Sprite Sheet & Image Sequence Export Dialog for MKC's Material Lab."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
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
from core.pbr import PBRChannel, PBRSettings
from exporters.flipbook import (
    FlipbookConfig,
    FlipbookExportResult,
    FlipbookMode,
)
from exporters.formats import ExportFormat
from ui.export_worker import ExportJobKind, ExportWorker
from ui.i18n import tr, tr_flipbook_mode
from ui.theme import COLORS


FLIPBOOK_GRID_PRESETS: tuple[tuple[str, tuple[int, int] | None], ...] = (
    ("4 × 4 (16 kare)", (4, 4)),
    ("8 × 8 (64 kare)", (8, 8)),
    ("2 × 2 (4 kare)", (2, 2)),
    ("6 × 6 (36 kare)", (6, 6)),
    ("Özel Izgara", None),
)

FRAME_RESOLUTIONS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("32 × 32 / kare", (32, 32)),
    ("64 × 64 / kare", (64, 64)),
    ("128 × 128 / kare", (128, 128)),
    ("256 × 256 / kare", (256, 256)),
    ("512 × 512 / kare", (512, 512)),
)


class FlipbookDialog(QDialog):
    """Export seamless u_time looping animations as Sprite Sheet atlases or frame sequences."""

    def __init__(
        self,
        engine: ComputeEngine,
        stack: LayerStack,
        pbr_settings: PBRSettings,
        *,
        base_name: str = "flipbook",
        default_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("dlg_flipbook_title"))
        self.setMinimumSize(560, 480)
        self.resize(610, 520)

        self._engine = engine
        self._stack = stack
        self._pbr_settings = pbr_settings
        self._syncing = False
        self._worker: ExportWorker | None = None
        self._last_error: str | None = None
        self._was_cancelled: bool = False
        self.last_result: FlipbookExportResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel(tr("dlg_flipbook_hdr"))
        title.setProperty("role", "panel-title")
        hdr.addWidget(title)
        hdr.addStretch(1)
        self.atlas_badge = QLabel("ATLAS: 1024×1024 · 16")
        self.atlas_badge.setProperty("role", "badge")
        hdr.addWidget(self.atlas_badge)
        root.addLayout(hdr)

        # Destination card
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
        self.name_edit.textChanged.connect(self._update_summary)
        dl.addWidget(self.name_edit, 1, 1, 1, 2)
        root.addWidget(dest_card)

        # Flipbook grid & format card
        cfg_card = QFrame()
        cfg_card.setProperty("card", True)
        cl = QGridLayout(cfg_card)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(8)

        lbl_mode = QLabel(tr("lbl_out_mode"))
        lbl_mode.setProperty("role", "mono-muted")
        cl.addWidget(lbl_mode, 0, 0)

        self.mode_combo = QComboBox()
        for mode in FlipbookMode:
            self.mode_combo.addItem(tr_flipbook_mode(mode.value), mode.value)
        self.mode_combo.currentIndexChanged.connect(self._update_summary)
        cl.addWidget(self.mode_combo, 0, 1, 1, 3)

        lbl_preset = QLabel(tr("lbl_grid_preset"))
        lbl_preset.setProperty("role", "mono-muted")
        cl.addWidget(lbl_preset, 1, 0)

        self.grid_preset_combo = QComboBox()
        for _label, grid in FLIPBOOK_GRID_PRESETS:
            if grid is None:
                lbl = tr("fb_custom_grid")
            else:
                lbl = f"{grid[0]} × {grid[1]} ({grid[0] * grid[1]} {tr('fb_frames_unit')})"
            self.grid_preset_combo.addItem(lbl, grid)
        self.grid_preset_combo.currentIndexChanged.connect(self._on_grid_preset_changed)
        cl.addWidget(self.grid_preset_combo, 1, 1, 1, 3)

        lbl_cols = QLabel(tr("lbl_cols"))
        lbl_cols.setProperty("role", "mono-muted")
        cl.addWidget(lbl_cols, 2, 0)

        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(1, 16)
        self.cols_spin.setValue(4)
        self.cols_spin.valueChanged.connect(self._on_grid_spin_changed)
        cl.addWidget(self.cols_spin, 2, 1)

        lbl_rows = QLabel(tr("lbl_rows"))
        lbl_rows.setProperty("role", "mono-muted")
        cl.addWidget(lbl_rows, 2, 2)

        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(1, 16)
        self.rows_spin.setValue(4)
        self.rows_spin.valueChanged.connect(self._on_grid_spin_changed)
        cl.addWidget(self.rows_spin, 2, 3)

        lbl_res = QLabel(tr("lbl_frame_size"))
        lbl_res.setProperty("role", "mono-muted")
        cl.addWidget(lbl_res, 3, 0)

        self.frame_res_combo = QComboBox()
        for _label, size in FRAME_RESOLUTIONS:
            self.frame_res_combo.addItem(f"{size[0]} × {size[1]} {tr('fb_per_frame')}", size)
        self.frame_res_combo.setCurrentIndex(3)  # 256x256
        self.frame_res_combo.currentIndexChanged.connect(self._update_summary)
        cl.addWidget(self.frame_res_combo, 3, 1)

        lbl_fmt = QLabel(tr("lbl_format"))
        lbl_fmt.setProperty("role", "mono-muted")
        cl.addWidget(lbl_fmt, 3, 2)

        self.format_combo = QComboBox()
        for fmt in ExportFormat:
            self.format_combo.addItem(fmt.display_name, fmt.value)
        self.format_combo.currentIndexChanged.connect(self._update_summary)
        cl.addWidget(self.format_combo, 3, 3)

        lbl_ch = QLabel(tr("lbl_channel_single"))
        lbl_ch.setProperty("role", "mono-muted")
        cl.addWidget(lbl_ch, 4, 0)

        self.channel_combo = QComboBox()
        for ch in PBRChannel:
            self.channel_combo.addItem(ch.label, ch.value)
        self.channel_combo.currentIndexChanged.connect(self._update_summary)
        cl.addWidget(self.channel_combo, 4, 1, 1, 3)

        root.addWidget(cfg_card)

        self.preview_lbl = QLabel("")
        self.preview_lbl.setProperty("role", "mono-muted")
        self.preview_lbl.setWordWrap(True)
        root.addWidget(self.preview_lbl)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setStyleSheet(
            f"QProgressBar {{ background-color: {COLORS['bg_input']}; "
            f"border: 1px solid {COLORS['border_subtle']}; border-radius: 4px; "
            f"height: 18px; text-align: center; color: {COLORS['text_primary']}; }}"
            f"QProgressBar::chunk {{ background-color: {COLORS['accent']}; border-radius: 3px; }}"
        )
        root.addWidget(self.progress)

        self.status_lbl = QLabel(tr("fb_ready"))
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

        self.run_btn = QPushButton(tr("btn_run_flipbook"))
        self.run_btn.setProperty("variant", "primary")
        self.run_btn.setMinimumWidth(160)
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.clicked.connect(self._on_run_clicked)
        footer.addWidget(self.run_btn)
        root.addLayout(footer)

        self._update_summary()

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Flipbook Klasörü Seç", self.dir_edit.text())
        if chosen:
            self.dir_edit.setText(chosen)

    def _on_grid_preset_changed(self, _idx: int) -> None:
        grid = self.grid_preset_combo.currentData()
        if isinstance(grid, tuple) and len(grid) == 2:
            self._syncing = True
            try:
                self.cols_spin.setValue(grid[0])
                self.rows_spin.setValue(grid[1])
            finally:
                self._syncing = False
        self._update_summary()

    def _on_grid_spin_changed(self, _val: int) -> None:
        if not self._syncing:
            self.grid_preset_combo.setCurrentIndex(len(FLIPBOOK_GRID_PRESETS) - 1)
        self._update_summary()

    def _update_summary(self) -> None:
        mode = FlipbookMode(self.mode_combo.currentData())
        cols = self.cols_spin.value()
        rows = self.rows_spin.value()
        frames = cols * rows
        fw, fh = self.frame_res_combo.currentData()
        fmt = ExportFormat(self.format_combo.currentData())
        base = self.name_edit.text().strip() or "flipbook"

        if mode == FlipbookMode.SPRITE_SHEET:
            sw, sh = cols * fw, rows * fh
            self.atlas_badge.setText(f"ATLAS: {sw}×{sh} · {frames} KARE")
            self.preview_lbl.setText(
                f"Çıktı: {base}_{cols}x{rows}{fmt.extension} ({sw}×{sh} px tek atlas)"
            )
        else:
            self.atlas_badge.setText(f"SEKANS: {frames} × {fw}×{fh}")
            self.preview_lbl.setText(
                f"Çıktı: {base}_000{fmt.extension} ··· {base}_{frames - 1:03d}{fmt.extension}"
            )

    def build_config(self) -> FlipbookConfig:
        cols = self.cols_spin.value()
        rows = self.rows_spin.value()
        return FlipbookConfig(
            output_dir=Path(self.dir_edit.text().strip() or "."),
            base_name=self.name_edit.text().strip() or "flipbook",
            mode=FlipbookMode(self.mode_combo.currentData()),
            cols=cols,
            rows=rows,
            frame_count=cols * rows,
            frame_resolution=self.frame_res_combo.currentData(),
            export_format=ExportFormat(self.format_combo.currentData()),
            channel=PBRChannel(self.channel_combo.currentData()),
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

    def start_flipbook_async(self, *, show_error_box: bool = True) -> ExportWorker:
        """Start Flipbook export asynchronously on an isolated thread-local EGL context."""
        if self.is_running:
            assert self._worker is not None
            return self._worker

        config = self.build_config()
        total = config.frame_count or (config.cols * config.rows)
        self._last_error = None
        self._was_cancelled = False
        self.last_result = None
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.status_lbl.setStyleSheet(
            f"color: {COLORS['text_secondary']}; background: transparent;"
        )
        self.status_lbl.setText(f"Arka plan GPU işçisi başlatılıyor (0/{total})...")
        self._set_running_ui(True)

        worker = ExportWorker(
            ExportJobKind.FLIPBOOK,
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
            self.status_lbl.setText("İptal ediliyor — mevcut karenin bitmesi bekleniyor...")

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

    def _on_worker_succeeded(self, result: FlipbookExportResult) -> None:
        self.last_result = result
        self.progress.setRange(0, max(1, result.frame_count))
        self.progress.setValue(result.frame_count)
        self.status_lbl.setStyleSheet(f"color: {COLORS['status_ok']}; background: transparent;")
        self.status_lbl.setText(
            tr(
                "fb_done",
                ms=result.elapsed_ms,
                frames=result.frame_count,
                files=len(result.files),
                w=result.sheet_resolution[0],
                h=result.sheet_resolution[1],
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
            QMessageBox.critical(self, "Flipbook Hatası", message)

    def _on_worker_finished(self) -> None:
        self._set_running_ui(False)

    def run_flipbook(self) -> FlipbookExportResult:
        self.start_flipbook_async(show_error_box=False)
        self.wait_for_finished()
        if self._last_error is not None:
            raise RuntimeError(self._last_error)
        if self.last_result is None:
            raise RuntimeError("Flipbook dışa aktarımı iptal edildi veya sonuç üretemedi.")
        return self.last_result

    def _on_run_clicked(self) -> None:
        self.start_flipbook_async(show_error_box=True)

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
