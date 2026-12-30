"""Thread-Safe Async QThread Worker for Material Export, Batch Seed & Flipbook.

CRITICAL EGL THREAD-SAFETY RULE:
ModernGL EGL contexts are strictly thread-local. Every ExportWorker receives
pure JSON snapshots (`stack_dict`, `pbr_dict`) and passes `engine=None` into
`exporters/`, ensuring the background thread allocates and destroys its own
isolated ComputeEngine + EGL context without ever touching the GUI thread's
OpenGL / EGL context.
"""

from __future__ import annotations

import copy
from enum import Enum
import threading
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from core.layer import LayerStack
from core.pbr import PBRSettings
from exporters.batch import BatchSeedConfig, export_batch_seeds
from exporters.flipbook import FlipbookConfig, export_flipbook
from exporters.pipeline import ExportCancelledError, ExportConfig, export_material


class ExportJobKind(str, Enum):
    MATERIAL = "material"
    BATCH_SEED = "batch_seed"
    FLIPBOOK = "flipbook"


class ExportWorker(QThread):
    """Background QThread executing GPU export jobs on a thread-local EGL context."""

    progress_changed = Signal(int, int, str)  # (current, total, step_text)
    succeeded = Signal(object)                # ExportResult | BatchExportResult | FlipbookExportResult
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        job_kind: ExportJobKind,
        stack_dict: dict[str, Any],
        pbr_dict: dict[str, Any],
        config: ExportConfig | BatchSeedConfig | FlipbookConfig,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._job_kind = job_kind
        self._stack_dict = copy.deepcopy(stack_dict)
        self._pbr_dict = copy.deepcopy(pbr_dict)
        self._config = copy.deepcopy(config)
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        """Signal cooperative cancellation from the GUI thread."""
        self._cancel_event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _check_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:  # noqa: D401
        """Run the export pipeline strictly on this worker thread's own EGL context."""
        try:
            stack = LayerStack.from_dict(copy.deepcopy(self._stack_dict))
            pbr = PBRSettings.from_dict(copy.deepcopy(self._pbr_dict))

            if self._job_kind == ExportJobKind.MATERIAL:
                assert isinstance(self._config, ExportConfig)

                def _on_mat_prog(cur: int, tot: int, msg: str) -> None:
                    self.progress_changed.emit(cur, tot, msg)

                result = export_material(
                    None,
                    stack,
                    pbr,
                    self._config,
                    progress_cb=_on_mat_prog,
                    cancel_check=self._check_cancelled,
                )
            elif self._job_kind == ExportJobKind.BATCH_SEED:
                assert isinstance(self._config, BatchSeedConfig)
                total = max(1, min(200, int(self._config.count)))
                self.progress_changed.emit(
                    0,
                    total,
                    f"Toplu varyasyon başlatılıyor (0/{total})...",
                )

                def _on_batch_prog(cur: int, tot: int, seed_offset: int) -> None:
                    self.progress_changed.emit(
                        cur,
                        tot,
                        f"Varyasyon {cur}/{tot} tamamlandı (Seed +{seed_offset})",
                    )

                result = export_batch_seeds(
                    None,
                    stack,
                    pbr,
                    self._config,
                    progress_cb=_on_batch_prog,
                    cancel_check=self._check_cancelled,
                )
            elif self._job_kind == ExportJobKind.FLIPBOOK:
                assert isinstance(self._config, FlipbookConfig)
                cols = max(1, min(16, int(self._config.cols)))
                rows = max(1, min(16, int(self._config.rows)))
                est_total = int(self._config.frame_count or (cols * rows))
                self.progress_changed.emit(
                    0,
                    est_total,
                    f"Flipbook kareleri üretiliyor (0/{est_total})...",
                )

                def _on_fb_prog(cur: int, tot: int, u_time: float) -> None:
                    self.progress_changed.emit(
                        cur,
                        tot,
                        f"Kare {cur}/{tot} işlendi (u_time = {u_time:.3f})",
                    )

                result = export_flipbook(
                    None,
                    stack,
                    pbr,
                    self._config,
                    progress_cb=_on_fb_prog,
                    cancel_check=self._check_cancelled,
                )
            else:
                raise ValueError(f"Unsupported export job kind: {self._job_kind}")

            self.succeeded.emit(result)
        except ExportCancelledError as exc:
            self.cancelled.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
