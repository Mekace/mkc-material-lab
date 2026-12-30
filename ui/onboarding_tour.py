"""Driver.js-Inspired Native Qt6 Spotlight Onboarding & Interactive Guide Overlay.

Renders a full-window Space Black dimmed scrim with a crisp MKC Burnt Orange
rounded spotlight cutout around the active target widget and a smart-positioned
floating popover card explaining how to build materials from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.i18n import get_language, tr
from ui.theme import COLORS, mkc_logo_pixmap


@dataclass(frozen=True)
class TourStep:
    """Single step in the Driver.js-style interactive spotlight tour."""

    title_key: str
    body_key: str
    tip_key: str
    target_getter: Callable[[], QWidget | None] | None = None
    preferred_side: str = "right"  # "center" | "right" | "left" | "top" | "bottom"
    on_enter: Callable[[], None] | None = None
    padding: int = 8


class SpotlightTourOverlay(QWidget):
    """Full-window Driver.js-style spotlight cutout & floating guide popover."""

    tour_finished = Signal(bool)  # True = completed all steps, False = skipped/closed
    language_requested = Signal(str)  # "en" | "tr"

    def __init__(
        self,
        host_window: QWidget,
        steps: list[TourStep],
        *,
        on_close_restore: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(host_window)
        self._host = host_window
        self._steps = list(steps)
        self._on_close_restore = on_close_restore
        self._index: int = 0
        self._spotlight_rect: QRect | None = None
        self._active: bool = False

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

        self._build_popover()
        self._host.installEventFilter(self)

    _CARD_WIDTH = 432

    def _build_popover(self) -> None:
        self.card = QFrame(self)
        self.card.setObjectName("tourCard")
        self.card.setFixedWidth(self._CARD_WIDTH)
        self.card.setStyleSheet(
            f"QFrame#tourCard {{ background-color: #131722; "
            f"border: 1.5px solid {COLORS['accent']}; border-radius: 8px; }}"
        )

        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        # Header row: MKC mark + step badge + progress dots + close X
        hdr = QHBoxLayout()
        hdr.setSpacing(8)

        self.logo_lbl = QLabel()
        self.logo_lbl.setStyleSheet("background: transparent; border: none;")
        pix = mkc_logo_pixmap(height=16)
        if not pix.isNull():
            self.logo_lbl.setPixmap(pix)
        hdr.addWidget(self.logo_lbl)

        self.step_badge = QLabel("STEP 1 / 8")
        self.step_badge.setProperty("role", "badge")
        hdr.addWidget(self.step_badge)

        # Inline EN / TR toggle so users can switch language directly inside the tour
        self.lang_en_btn = QPushButton("EN")
        self.lang_en_btn.setCheckable(True)
        self.lang_en_btn.setProperty("variant", "pill")
        self.lang_en_btn.setFixedHeight(22)
        self.lang_en_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lang_en_btn.clicked.connect(lambda: self.language_requested.emit("en"))
        hdr.addWidget(self.lang_en_btn)

        self.lang_tr_btn = QPushButton("TR")
        self.lang_tr_btn.setCheckable(True)
        self.lang_tr_btn.setProperty("variant", "pill")
        self.lang_tr_btn.setFixedHeight(22)
        self.lang_tr_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lang_tr_btn.clicked.connect(lambda: self.language_requested.emit("tr"))
        hdr.addWidget(self.lang_tr_btn)

        hdr.addStretch(1)

        self._dots_layout = QHBoxLayout()
        self._dots_layout.setSpacing(4)
        self._dots: list[QLabel] = []
        for _ in self._steps:
            dot = QLabel()
            dot.setFixedSize(7, 7)
            self._dots.append(dot)
            self._dots_layout.addWidget(dot)
        hdr.addLayout(self._dots_layout)

        self.close_btn = QPushButton("×")
        self.close_btn.setFixedSize(24, 24)
        self.close_btn.setProperty("variant", "tool")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.setStyleSheet(
            f"QPushButton {{ padding: 0px; font-size: 14px; font-weight: 700; "
            f"color: {COLORS['text_secondary']}; background: transparent; border: none; }}"
            f"QPushButton:hover {{ color: {COLORS['text_primary']}; }}"
        )
        self.close_btn.clicked.connect(lambda: self.finish(completed=False))
        hdr.addWidget(self.close_btn)
        layout.addLayout(hdr)

        inner_w = self._CARD_WIDTH - 36  # 18px left + 18px right

        # Step title
        self.title_lbl = QLabel("")
        self.title_lbl.setWordWrap(True)
        self.title_lbl.setFixedWidth(inner_w)
        self.title_lbl.setStyleSheet(
            f"color: {COLORS['text_primary']}; font-size: 15px; font-weight: 700; "
            "background: transparent; border: none;"
        )
        layout.addWidget(self.title_lbl)

        # Step explanation body
        self.body_lbl = QLabel("")
        self.body_lbl.setWordWrap(True)
        self.body_lbl.setFixedWidth(inner_w)
        self.body_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.body_lbl.setStyleSheet(
            f"color: #D8D3CA; font-size: 12px; "
            "background: transparent; border: none;"
        )
        layout.addWidget(self.body_lbl)

        # Highlighted Recipe / Tip callout box
        self.tip_box = QFrame()
        self.tip_box.setObjectName("tourTip")
        self.tip_box.setStyleSheet(
            f"QFrame#tourTip {{ background-color: {COLORS['bg_selected']}; "
            f"border: 1px solid {COLORS['border_strong']}; "
            f"border-left: 3px solid {COLORS['accent']}; border-radius: 4px; }}"
        )
        tl = QVBoxLayout(self.tip_box)
        tl.setContentsMargins(10, 9, 10, 9)
        self.tip_lbl = QLabel("")
        self.tip_lbl.setWordWrap(True)
        self.tip_lbl.setFixedWidth(inner_w - 24)
        self.tip_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.tip_lbl.setProperty("role", "mono")
        self.tip_lbl.setStyleSheet(
            f"color: {COLORS['accent_amber']}; font-size: 10.5px; "
            "background: transparent; border: none;"
        )
        tl.addWidget(self.tip_lbl)
        layout.addWidget(self.tip_box)

        # Footer controls: Skip on left, Back + Next/Finish on right
        footer = QHBoxLayout()
        footer.setSpacing(8)

        self.skip_btn = QPushButton("Skip Tour")
        self.skip_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.skip_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; "
            f"color: {COLORS['text_muted']}; font-size: 11px; padding: 4px 2px; }}"
            f"QPushButton:hover {{ color: {COLORS['text_primary']}; }}"
        )
        self.skip_btn.clicked.connect(lambda: self.finish(completed=False))
        footer.addWidget(self.skip_btn)

        footer.addStretch(1)

        self.back_btn = QPushButton("← Back")
        self.back_btn.setProperty("variant", "tool")
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.clicked.connect(self.prev_step)
        footer.addWidget(self.back_btn)

        self.next_btn = QPushButton("Next →")
        self.next_btn.setProperty("variant", "primary")
        self.next_btn.setMinimumWidth(108)
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.clicked.connect(self.next_step)
        footer.addWidget(self.next_btn)

        layout.addLayout(footer)

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def step_count(self) -> int:
        return len(self._steps)

    def start(self, step_index: int = 0) -> None:
        """Show the spotlight overlay and jump to `step_index`."""
        if not self._steps:
            return
        self._active = True
        self.setGeometry(self._host.rect())
        self.show()
        self.raise_()
        self.setFocus()
        self.go_to_step(step_index)

    def go_to_step(self, index: int) -> None:
        if not self._steps:
            return
        self._index = max(0, min(len(self._steps) - 1, int(index)))
        step = self._steps[self._index]
        if step.on_enter is not None:
            step.on_enter()
        self.retranslate_ui()
        self._recompute_layout()

    def next_step(self) -> None:
        if self._index + 1 < len(self._steps):
            self.go_to_step(self._index + 1)
        else:
            self.finish(completed=True)

    def prev_step(self) -> None:
        if self._index > 0:
            self.go_to_step(self._index - 1)

    def finish(self, *, completed: bool) -> None:
        if not self._active:
            return
        self._active = False
        self.hide()
        if self._on_close_restore is not None:
            self._on_close_restore()
        self.tour_finished.emit(completed)

    def retranslate_ui(self) -> None:
        """Refresh card text live when the user toggles EN / TR."""
        if not self._steps:
            return
        step = self._steps[self._index]
        total = len(self._steps)
        is_last = self._index == total - 1

        self.step_badge.setText(tr("tour_step_badge", cur=self._index + 1, total=total))
        active_lang = get_language()
        self.lang_en_btn.blockSignals(True)
        self.lang_tr_btn.blockSignals(True)
        self.lang_en_btn.setChecked(active_lang == "en")
        self.lang_tr_btn.setChecked(active_lang == "tr")
        self.lang_en_btn.blockSignals(False)
        self.lang_tr_btn.blockSignals(False)
        self.title_lbl.setText(tr(step.title_key))
        self.body_lbl.setText(tr(step.body_key))
        self.tip_lbl.setText(tr(step.tip_key))
        self.skip_btn.setText(tr("tour_skip"))
        self.back_btn.setText(tr("tour_back"))
        self.back_btn.setVisible(self._index > 0)
        self.next_btn.setText(tr("tour_finish") if is_last else tr("tour_next"))

        for i, dot in enumerate(self._dots):
            if i == self._index:
                col = COLORS["accent"]
            elif i < self._index:
                col = COLORS["accent_amber"]
            else:
                col = COLORS["border_strong"]
            dot.setStyleSheet(
                f"background-color: {col}; border-radius: 3px; border: none;"
            )

        self._fit_card_height()
        if self._active:
            self._recompute_layout()

    def _fit_card_height(self) -> None:
        """Compute exact height for multi-line wrapped QLabels so text never clips."""
        for lbl in (self.title_lbl, self.body_lbl, self.tip_lbl):
            h = lbl.heightForWidth(lbl.width())
            if h > 0:
                lbl.setFixedHeight(h + 4)
        card_layout = self.card.layout()
        if card_layout is not None:
            card_layout.invalidate()
            card_layout.activate()
            target_h = card_layout.totalSizeHint().height()
            self.card.setFixedSize(self._CARD_WIDTH, max(160, target_h))

    def _compute_spotlight_rect(self) -> QRect | None:
        step = self._steps[self._index]
        if step.target_getter is None:
            return None
        widget = step.target_getter()
        if widget is None or not widget.isVisible():
            return None
        top_left = widget.mapTo(self._host, QPoint(0, 0))
        pad = step.padding
        rect = QRect(
            top_left.x() - pad,
            top_left.y() - pad,
            widget.width() + pad * 2,
            widget.height() + pad * 2,
        )
        return rect.intersected(self.rect().adjusted(4, 4, -4, -4))

    def _recompute_layout(self) -> None:
        self.setGeometry(self._host.rect())
        self._spotlight_rect = self._compute_spotlight_rect()
        self._fit_card_height()
        cw, ch = self.card.width(), self.card.height()
        w, h = self.width(), self.height()
        margin = 18
        gap = 16

        sr = self._spotlight_rect
        step = self._steps[self._index]

        if sr is None or step.preferred_side == "center":
            x = (w - cw) // 2
            y = (h - ch) // 2
        else:
            candidates = {
                "right": (sr.right() + gap, sr.top() + (sr.height() - ch) // 2),
                "left": (sr.left() - gap - cw, sr.top() + (sr.height() - ch) // 2),
                "bottom": (sr.left() + (sr.width() - cw) // 2, sr.bottom() + gap),
                "top": (sr.left() + (sr.width() - cw) // 2, sr.top() - gap - ch),
            }
            order = [step.preferred_side] + [
                s for s in ("right", "left", "bottom", "top") if s != step.preferred_side
            ]
            chosen: tuple[int, int] | None = None
            for side in order:
                cx, cy = candidates[side]
                cx_c = max(margin, min(w - cw - margin, cx))
                cy_c = max(margin, min(h - ch - margin, cy))
                card_rect = QRect(cx_c, cy_c, cw, ch)
                if not card_rect.intersects(sr):
                    chosen = (cx_c, cy_c)
                    break
            if chosen is not None:
                x, y = chosen
            else:
                x = max(margin, min(w - cw - margin, (w - cw) // 2))
                y = max(margin, min(h - ch - margin, (h - ch) // 2))

        self.card.move(x, y)
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        scrim = QPainterPath()
        scrim.setFillRule(Qt.FillRule.OddEvenFill)
        scrim.addRect(QRectF(self.rect()))

        if self._spotlight_rect is not None and not self._spotlight_rect.isEmpty():
            spot_f = QRectF(self._spotlight_rect)
            scrim.addRoundedRect(spot_f, 8.0, 8.0)

        painter.fillPath(scrim, QColor(8, 9, 13, 198))

        if self._spotlight_rect is not None and not self._spotlight_rect.isEmpty():
            spot_f = QRectF(self._spotlight_rect)
            # Subtle Burnt Orange outer glow
            painter.setPen(QPen(QColor(234, 88, 12, 85), 6.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(spot_f.adjusted(-1.0, -1.0, 1.0, 1.0), 9.0, 9.0)
            # Crisp Burnt Orange Driver.js spotlight frame
            painter.setPen(QPen(QColor(COLORS["accent"]), 2.0))
            painter.drawRoundedRect(spot_f, 8.0, 8.0)

        painter.end()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._host and self._active and event.type() == QEvent.Type.Resize:
            self._recompute_layout()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.next_step()
            event.accept()
            return
        if key == Qt.Key.Key_Left:
            self.prev_step()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.finish(completed=False)
            event.accept()
            return
        super().keyPressEvent(event)
