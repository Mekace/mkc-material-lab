"""Center Panel: Real-time 2D Single, 2D 3x3 Tiling, and 3D PBR Sphere/Cube Viewport."""

from __future__ import annotations

from enum import Enum

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.pbr import PBRChannel
from ui.i18n import tr
from ui.theme import COLORS, draw_blueprint_grid, mono_font
from ui.viewport3d import Viewport3DWidget


class ViewportMode(str, Enum):
    SINGLE_2D = "single_2d"
    TILING_3X3 = "tiling_3x3"
    PBR_3D = "pbr_3d"


class _BlueprintCanvas2D(QWidget):
    """Interactive pan/zoom 2D canvas with MKC technical grid & 3x3 seamless tiling."""

    zoom_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 320)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self._mode: ViewportMode = ViewportMode.SINGLE_2D
        self._channel: PBRChannel = PBRChannel.COMPOSITE
        self._show_seam_guides: bool = False
        self._nearest_filter: bool = False
        self._float_image: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._tex_size: tuple[int, int] = (0, 0)

        self._zoom: float = 1.0
        self._pan: QPointF = QPointF(0.0, 0.0)
        self._needs_initial_fit: bool = True

        self._dragging: bool = False
        self._last_mouse_pos: QPointF = QPointF()
        self._hover_info: str = ""

        self._checker_brush = self._create_checker_brush()

    @staticmethod
    def _create_checker_brush() -> QBrush:
        tile = QPixmap(16, 16)
        p = QPainter(tile)
        p.fillRect(0, 0, 16, 16, QColor("#11131B"))
        p.fillRect(0, 0, 8, 8, QColor("#1A1D28"))
        p.fillRect(8, 8, 8, 8, QColor("#1A1D28"))
        p.end()
        return QBrush(tile)

    @property
    def mode(self) -> ViewportMode:
        return self._mode

    @property
    def zoom(self) -> float:
        return self._zoom

    @property
    def show_seam_guides(self) -> bool:
        return self._show_seam_guides

    def set_channel(self, channel: PBRChannel) -> None:
        self._channel = channel
        self.update()

    def set_mode(self, mode: ViewportMode) -> None:
        if mode == ViewportMode.PBR_3D or self._mode == mode:
            return
        self._mode = mode
        self.fit_to_view()

    def set_show_seam_guides(self, show: bool) -> None:
        self._show_seam_guides = bool(show)
        self.update()

    def set_nearest_filter(self, enabled: bool) -> None:
        self._nearest_filter = bool(enabled)
        self.update()

    @property
    def nearest_filter(self) -> bool:
        return self._nearest_filter

    def set_zoom(self, zoom: float) -> None:
        clamped = max(0.1, min(16.0, float(zoom)))
        if abs(clamped - self._zoom) < 1e-4:
            return
        self._zoom = clamped
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_by(self, factor: float) -> None:
        self.set_zoom(self._zoom * factor)

    def reset_100(self) -> None:
        self._pan = QPointF(0.0, 0.0)
        self.set_zoom(1.0)
        self.update()

    def fit_to_view(self) -> None:
        """Fit single tile or 3x3 tiling grid comfortably inside the viewport."""
        self._pan = QPointF(0.0, 0.0)
        tex_w, tex_h = self._tex_size
        if tex_w <= 0 or tex_h <= 0 or self.width() <= 32 or self.height() <= 32:
            self._needs_initial_fit = True
            self.update()
            return

        mult = 3 if self._mode == ViewportMode.TILING_3X3 else 1
        avail_w = max(64.0, self.width() - 64.0)
        avail_h = max(64.0, self.height() - 64.0)
        fit_zoom = min(avail_w / (tex_w * mult), avail_h / (tex_h * mult))
        self._zoom = max(0.1, min(8.0, fit_zoom))
        self._needs_initial_fit = False
        self.zoom_changed.emit(self._zoom)
        self.update()

    def set_rgba32f_image(self, arr: np.ndarray) -> None:
        """Upload a (H, W, 4) float32 RGBA array from ComputeEngine for display."""
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"Expected (H, W, 4) RGBA32F array, got {arr.shape}")

        h, w, _ = arr.shape
        size_changed = (w, h) != self._tex_size
        self._float_image = np.ascontiguousarray(arr, dtype=np.float32)

        clamped = np.clip(self._float_image, 0.0, 1.0)
        u8 = np.ascontiguousarray(np.rint(clamped * 255.0).astype(np.uint8))
        qimg = QImage(u8.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
        self._pixmap = QPixmap.fromImage(qimg)
        self._tex_size = (w, h)

        if self._needs_initial_fit or size_changed:
            self.fit_to_view()
        else:
            self.update()

    def _tile_geometry(self) -> tuple[int, int, int, int]:
        tex_w, tex_h = self._tex_size
        tile_w = max(1, int(round(tex_w * self._zoom)))
        tile_h = max(1, int(round(tex_h * self._zoom)))
        cx = int(round(self.width() * 0.5 + self._pan.x()))
        cy = int(round(self.height() * 0.5 + self._pan.y()))
        left = cx - tile_w // 2
        top = cy - tile_h // 2
        return left, top, tile_w, tile_h

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._needs_initial_fit and self._tex_size[0] > 0:
            self.fit_to_view()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        canvas_rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        grid_origin = QPointF(
            self.width() * 0.5 + self._pan.x(),
            self.height() * 0.5 + self._pan.y(),
        )
        draw_blueprint_grid(painter, canvas_rect, grid_origin, minor_step=24.0, major_every=5)

        if self._pixmap is None or self._tex_size[0] <= 0:
            painter.setFont(mono_font(10))
            painter.setPen(QColor(COLORS["text_muted"]))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                tr("canvas_empty"),
            )
            painter.end()
            return

        left, top, tile_w, tile_h = self._tile_geometry()
        tex_w, tex_h = self._tex_size
        use_nearest = self._nearest_filter or (tex_w <= 128 and tex_h <= 128) or self._zoom >= 2.0
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            not use_nearest,
        )

        ch_tag = self._channel.label.upper()

        if self._mode == ViewportMode.SINGLE_2D:
            target = QRect(left, top, tile_w, tile_h)
            painter.fillRect(target, self._checker_brush)
            painter.drawPixmap(target, self._pixmap)

            painter.setPen(QPen(QColor(COLORS["border_strong"]), 1.0))
            painter.drawRect(target.adjusted(0, 0, -1, -1))
            self._draw_corner_ticks(painter, target, QColor(COLORS["accent"]))

            tex_w, tex_h = self._tex_size
            painter.setFont(mono_font(8))
            painter.setPen(QColor(COLORS["text_secondary"]))
            painter.drawText(
                left,
                top + tile_h + 15,
                f"2D SINGLE · {ch_tag} · {tex_w}×{tex_h} px · RGBA32F",
            )
        else:
            grid_rect = QRect(left - tile_w, top - tile_h, tile_w * 3, tile_h * 3)
            painter.fillRect(grid_rect, self._checker_brush)

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    tile_rect = QRect(left + dx * tile_w, top + dy * tile_h, tile_w, tile_h)
                    painter.drawPixmap(tile_rect, self._pixmap)

            painter.setPen(QPen(QColor(COLORS["border_strong"]), 1.0))
            painter.drawRect(grid_rect.adjusted(0, 0, -1, -1))

            if self._show_seam_guides:
                dash_pen = QPen(QColor(COLORS["accent"]), 1.0, Qt.PenStyle.DashLine)
                painter.setPen(dash_pen)
                for step in (1, 2):
                    sx = grid_rect.left() + step * tile_w
                    sy = grid_rect.top() + step * tile_h
                    painter.drawLine(sx, grid_rect.top(), sx, grid_rect.bottom())
                    painter.drawLine(grid_rect.left(), sy, grid_rect.right(), sy)

                center_rect = QRect(left, top, tile_w, tile_h)
                painter.setPen(QPen(QColor(COLORS["accent"]), 1.5))
                painter.drawRect(center_rect.adjusted(0, 0, -1, -1))

            tex_w, tex_h = self._tex_size
            painter.setFont(mono_font(8))
            painter.setPen(QColor(COLORS["text_secondary"]))
            painter.drawText(
                grid_rect.left(),
                grid_rect.bottom() + 16,
                f"3×3 SEAMLESS TILING · {ch_tag} · {tex_w}×{tex_h} px / TILE",
            )

        if self._hover_info:
            painter.setFont(mono_font(8))
            fm = painter.fontMetrics()
            text_w = fm.horizontalAdvance(self._hover_info)
            hud_rect = QRect(12, self.height() - 30, text_w + 16, 22)
            painter.fillRect(hud_rect, QColor(8, 9, 13, 225))
            painter.setPen(QPen(QColor(COLORS["border_strong"]), 1.0))
            painter.drawRect(hud_rect)
            painter.setPen(QColor(COLORS["accent_hover"]))
            painter.drawText(
                hud_rect.adjusted(8, 0, -8, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._hover_info,
            )

        painter.end()

    @staticmethod
    def _draw_corner_ticks(painter: QPainter, rect: QRect, color: QColor) -> None:
        tick = 7
        painter.setPen(QPen(color, 1.5))
        l, t, r, b = rect.left(), rect.top(), rect.right(), rect.bottom()
        painter.drawLine(l, t, l + tick, t)
        painter.drawLine(l, t, l, t + tick)
        painter.drawLine(r, t, r - tick, t)
        painter.drawLine(r, t, r, t + tick)
        painter.drawLine(l, b, l + tick, b)
        painter.drawLine(l, b, l, b - tick)
        painter.drawLine(r, b, r - tick, b)
        painter.drawLine(r, b, r, b - tick)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        old_zoom = self._zoom
        new_zoom = max(0.1, min(16.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-4:
            return

        cursor = event.position()
        center = QPointF(self.width() * 0.5, self.height() * 0.5)
        rel = cursor - (center + self._pan)
        scale_ratio = new_zoom / old_zoom
        self._pan = self._pan + rel * (1.0 - scale_ratio)
        self._zoom = new_zoom
        self.zoom_changed.emit(self._zoom)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._dragging = True
            self._last_mouse_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._dragging:
            delta = pos - self._last_mouse_pos
            self._last_mouse_pos = pos
            self._pan += delta
            self.update()
            return

        self._update_hover_sample(pos.toPoint())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.fit_to_view()

    def leaveEvent(self, _event: object) -> None:
        if self._hover_info:
            self._hover_info = ""
            self.update()

    def _update_hover_sample(self, pt: QPoint) -> None:
        if self._float_image is None or self._tex_size[0] <= 0:
            return
        left, top, tile_w, tile_h = self._tile_geometry()
        bounds = (
            QRect(left, top, tile_w, tile_h)
            if self._mode == ViewportMode.SINGLE_2D
            else QRect(left - tile_w, top - tile_h, tile_w * 3, tile_h * 3)
        )
        if not bounds.contains(pt):
            if self._hover_info:
                self._hover_info = ""
                self.update()
            return

        u = ((pt.x() - left) / float(tile_w)) % 1.0
        v_top = ((pt.y() - top) / float(tile_h)) % 1.0
        tex_w, tex_h = self._tex_size
        px = min(tex_w - 1, max(0, int(u * tex_w)))
        py = min(tex_h - 1, max(0, int(v_top * tex_h)))
        r, g, b, a = self._float_image[py, px]
        self._hover_info = (
            f"UV ({u:.3f}, {1.0 - v_top:.3f})  |  "
            f"RGBA32F ({r:.3f}, {g:.3f}, {b:.3f}, {a:.2f})"
        )
        self.update()


class TextureViewport(QFrame):
    """Center Viewport container supporting 2D Single, 2D 3x3 Tiling, 3D PBR, and u_time Playback."""

    mode_changed = Signal(object)      # ViewportMode
    channel_changed = Signal(object)   # PBRChannel
    preview3d_changed = Signal()
    custom_mesh_requested = Signal(str)
    playback_toggled = Signal(bool)
    time_scrubbed = Signal(float)      # normalized [0.0 .. 1.0)
    fps_changed = Signal(int)
    flipbook_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("panel", True)

        self._mode: ViewportMode = ViewportMode.SINGLE_2D
        self._channel: PBRChannel = PBRChannel.COMPOSITE
        self._syncing_time: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top HUD toolbar
        toolbar = QFrame()
        toolbar.setStyleSheet(
            f"background-color: {COLORS['bg_panel']}; "
            f"border-bottom: 1px solid {COLORS['border_subtle']};"
        )
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(10, 6, 10, 6)
        tb_layout.setSpacing(6)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)

        self.single_btn = QPushButton(tr("mode_2d_single"))
        self.single_btn.setCheckable(True)
        self.single_btn.setChecked(True)
        self.single_btn.setProperty("variant", "mode")
        self.single_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.single_btn.setToolTip(tr("tip_single"))
        self.single_btn.clicked.connect(lambda: self.set_mode(ViewportMode.SINGLE_2D))
        self._mode_group.addButton(self.single_btn)
        tb_layout.addWidget(self.single_btn)

        self.tiling_btn = QPushButton(tr("mode_2d_tiling"))
        self.tiling_btn.setCheckable(True)
        self.tiling_btn.setProperty("variant", "mode")
        self.tiling_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tiling_btn.setToolTip(tr("tip_tiling"))
        self.tiling_btn.clicked.connect(lambda: self.set_mode(ViewportMode.TILING_3X3))
        self._mode_group.addButton(self.tiling_btn)
        tb_layout.addWidget(self.tiling_btn)

        self.pbr3d_btn = QPushButton(tr("mode_3d_pbr"))
        self.pbr3d_btn.setCheckable(True)
        self.pbr3d_btn.setProperty("variant", "mode")
        self.pbr3d_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pbr3d_btn.setToolTip(tr("tip_3d"))
        self.pbr3d_btn.clicked.connect(lambda: self.set_mode(ViewportMode.PBR_3D))
        self._mode_group.addButton(self.pbr3d_btn)
        tb_layout.addWidget(self.pbr3d_btn)

        self.seam_btn = QPushButton(tr("btn_seam"))
        self.seam_btn.setCheckable(True)
        self.seam_btn.setProperty("variant", "tool")
        self.seam_btn.setEnabled(False)
        self.seam_btn.setToolTip(tr("tip_seam"))
        self.seam_btn.toggled.connect(self._on_seam_toggled)
        tb_layout.addWidget(self.seam_btn)

        self.nearest_btn = QPushButton(tr("btn_nn"))
        self.nearest_btn.setCheckable(True)
        self.nearest_btn.setProperty("variant", "tool")
        self.nearest_btn.setToolTip(tr("tip_nn"))
        self.nearest_btn.toggled.connect(self._on_nearest_toggled)
        tb_layout.addWidget(self.nearest_btn)

        tb_layout.addStretch(1)

        # 2D Zoom controls group
        self._zoom_controls_widget = QWidget()
        self._zoom_controls_widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        zl = QHBoxLayout(self._zoom_controls_widget)
        zl.setContentsMargins(0, 0, 0, 0)
        zl.setSpacing(5)

        self.zoom_out_btn = QPushButton("−")
        self.zoom_out_btn.setProperty("variant", "tool")
        self.zoom_out_btn.setFixedWidth(28)
        self.zoom_out_btn.clicked.connect(lambda: self.canvas.zoom_by(1.0 / 1.25))
        zl.addWidget(self.zoom_out_btn)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setProperty("role", "badge")
        self.zoom_label.setMinimumWidth(52)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        zl.addWidget(self.zoom_label)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setProperty("variant", "tool")
        self.zoom_in_btn.setFixedWidth(28)
        self.zoom_in_btn.clicked.connect(lambda: self.canvas.zoom_by(1.25))
        zl.addWidget(self.zoom_in_btn)

        self.fit_btn = QPushButton(tr("btn_fit"))
        self.fit_btn.setProperty("variant", "tool")
        self.fit_btn.setMinimumWidth(52)
        self.fit_btn.setToolTip(tr("tip_fit"))
        self.fit_btn.clicked.connect(self.fit_to_view)
        zl.addWidget(self.fit_btn)

        self.one_to_one_btn = QPushButton("1:1")
        self.one_to_one_btn.setProperty("variant", "tool")
        self.one_to_one_btn.setToolTip(tr("tip_1to1"))
        self.one_to_one_btn.clicked.connect(lambda: self.canvas.reset_100())
        zl.addWidget(self.one_to_one_btn)

        tb_layout.addWidget(self._zoom_controls_widget)

        self.telemetry_badge = QLabel("512×512 · RGBA32F")
        self.telemetry_badge.setProperty("role", "badge")
        tb_layout.addWidget(self.telemetry_badge)

        root.addWidget(toolbar)

        # Secondary 2D PBR Channel Bar (inspect Height / Albedo / Normal / Roughness / AO / Metallic)
        self.channel_bar = QFrame()
        self.channel_bar.setStyleSheet(
            f"background-color: {COLORS['bg_void']}; "
            f"border-bottom: 1px solid {COLORS['border_subtle']};"
        )
        ch_layout = QHBoxLayout(self.channel_bar)
        ch_layout.setContentsMargins(10, 4, 10, 4)
        ch_layout.setSpacing(5)

        self.ch_lbl = QLabel(tr("lbl_channel"))
        self.ch_lbl.setProperty("role", "section-title")
        ch_layout.addWidget(self.ch_lbl)

        self._channel_group = QButtonGroup(self)
        self._channel_group.setExclusive(True)
        self._channel_buttons: dict[PBRChannel, QPushButton] = {}
        for channel in PBRChannel:
            btn = QPushButton(channel.label)
            btn.setCheckable(True)
            btn.setChecked(channel == PBRChannel.COMPOSITE)
            btn.setProperty("variant", "pill")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, ch=channel: self.set_channel(ch))
            self._channel_group.addButton(btn)
            self._channel_buttons[channel] = btn
            ch_layout.addWidget(btn)

        ch_layout.addStretch(1)
        root.addWidget(self.channel_bar)

        # Stacked viewport area (Page 0: 2D/Tiling Canvas; Page 1: 3D PBR Preview)
        self._stack = QStackedWidget()
        self.canvas = _BlueprintCanvas2D()
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self._stack.addWidget(self.canvas)

        self.viewport3d = Viewport3DWidget()
        self.viewport3d.state_changed.connect(self.preview3d_changed.emit)
        self.viewport3d.custom_mesh_requested.connect(self.custom_mesh_requested.emit)
        self._stack.addWidget(self.viewport3d)

        root.addWidget(self._stack, 1)

        # Compact Bottom Animation / Flipbook Playback Strip (u_time 0.0 .. 1.0 loop)
        anim_bar = QFrame()
        anim_bar.setStyleSheet(
            f"background-color: {COLORS['bg_panel']}; "
            f"border-top: 1px solid {COLORS['border_subtle']};"
        )
        al = QHBoxLayout(anim_bar)
        al.setContentsMargins(10, 5, 10, 5)
        al.setSpacing(8)

        self.play_btn = QPushButton(tr("btn_play"))
        self.play_btn.setCheckable(True)
        self.play_btn.setProperty("variant", "tool")
        self.play_btn.setMinimumWidth(82)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.setToolTip(tr("tip_play"))
        self.play_btn.toggled.connect(self._on_play_toggled)
        al.addWidget(self.play_btn)

        t_lbl = QLabel("u_time")
        t_lbl.setProperty("role", "mono-muted")
        al.addWidget(t_lbl)

        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, 999)
        self.time_slider.setValue(0)
        self.time_slider.valueChanged.connect(self._on_time_slider_changed)
        al.addWidget(self.time_slider, 1)

        self.time_readout = QLabel("0.000")
        self.time_readout.setProperty("role", "badge")
        self.time_readout.setMinimumWidth(52)
        self.time_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        al.addWidget(self.time_readout)

        fps_lbl = QLabel("FPS")
        fps_lbl.setProperty("role", "mono-muted")
        al.addWidget(fps_lbl)

        self.fps_combo = QComboBox()
        for fps in (8, 12, 16, 24, 30, 60):
            self.fps_combo.addItem(str(fps), fps)
        self.fps_combo.setCurrentIndex(3)  # 24 FPS
        self.fps_combo.setFixedWidth(62)
        self.fps_combo.currentIndexChanged.connect(
            lambda _i: self.fps_changed.emit(int(self.fps_combo.currentData()))
        )
        al.addWidget(self.fps_combo)

        self.flipbook_btn = QPushButton(tr("btn_flipbook"))
        self.flipbook_btn.setProperty("variant", "tool")
        self.flipbook_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.flipbook_btn.setToolTip(tr("tip_flipbook"))
        self.flipbook_btn.clicked.connect(self.flipbook_requested.emit)
        al.addWidget(self.flipbook_btn)

        self.anim_bar = anim_bar
        root.addWidget(anim_bar)

    def retranslate_ui(self) -> None:
        self.single_btn.setText(tr("mode_2d_single"))
        self.single_btn.setToolTip(tr("tip_single"))
        self.tiling_btn.setText(tr("mode_2d_tiling"))
        self.tiling_btn.setToolTip(tr("tip_tiling"))
        self.pbr3d_btn.setText(tr("mode_3d_pbr"))
        self.pbr3d_btn.setToolTip(tr("tip_3d"))
        self.seam_btn.setText(tr("btn_seam"))
        self.seam_btn.setToolTip(tr("tip_seam"))
        self.nearest_btn.setText(tr("btn_nn"))
        self.nearest_btn.setToolTip(tr("tip_nn"))
        self.fit_btn.setText(tr("btn_fit"))
        self.fit_btn.setToolTip(tr("tip_fit"))
        self.one_to_one_btn.setToolTip(tr("tip_1to1"))
        self.ch_lbl.setText(tr("lbl_channel"))
        self.play_btn.setText(tr("btn_pause") if self.play_btn.isChecked() else tr("btn_play"))
        self.play_btn.setToolTip(tr("tip_play"))
        self.flipbook_btn.setText(tr("btn_flipbook"))
        self.flipbook_btn.setToolTip(tr("tip_flipbook"))
        self.canvas.update()
        self.viewport3d.retranslate_ui()

    @property
    def mode(self) -> ViewportMode:
        return self._mode

    @property
    def active_channel(self) -> PBRChannel:
        return self._channel

    def set_mode(self, mode: ViewportMode) -> None:
        self._mode = mode
        self.single_btn.setChecked(mode == ViewportMode.SINGLE_2D)
        self.tiling_btn.setChecked(mode == ViewportMode.TILING_3X3)
        self.pbr3d_btn.setChecked(mode == ViewportMode.PBR_3D)

        is_3d = mode == ViewportMode.PBR_3D
        self.seam_btn.setVisible(not is_3d)
        self.seam_btn.setEnabled(mode == ViewportMode.TILING_3X3)
        self.nearest_btn.setVisible(not is_3d)
        self._zoom_controls_widget.setVisible(not is_3d)
        self.channel_bar.setVisible(not is_3d)

        if is_3d:
            self._stack.setCurrentWidget(self.viewport3d)
        else:
            self._stack.setCurrentWidget(self.canvas)
            self.canvas.set_mode(mode)

        self.mode_changed.emit(mode)

    def set_channel(self, channel: PBRChannel) -> None:
        if self._channel == channel:
            return
        self._channel = channel
        for ch, btn in self._channel_buttons.items():
            btn.setChecked(ch == channel)
        self.canvas.set_channel(channel)
        self.channel_changed.emit(channel)

    def toggle_seam_guides(self) -> None:
        if self._mode == ViewportMode.TILING_3X3:
            self.seam_btn.setChecked(not self.seam_btn.isChecked())

    def fit_to_view(self) -> None:
        if self._mode == ViewportMode.PBR_3D:
            self.viewport3d.reset_camera_and_light()
        else:
            self.canvas.fit_to_view()

    def update_image(self, rgba32f: np.ndarray, elapsed_ms: float | None = None) -> None:
        """Display the latest RGBA32F texture in 2D/Tiling canvas."""
        self.canvas.set_rgba32f_image(rgba32f)
        h, w = rgba32f.shape[0], rgba32f.shape[1]
        if elapsed_ms is not None:
            self.telemetry_badge.setText(f"{w}×{h} · RGBA32F · {elapsed_ms:.1f} ms")
        else:
            self.telemetry_badge.setText(f"{w}×{h} · RGBA32F")

    def update_3d_frame(
        self,
        rgba_u8: np.ndarray,
        tex_resolution: tuple[int, int],
        elapsed_ms: float | None = None,
    ) -> None:
        """Display the latest lit 3D PBR frame in the 3D viewport."""
        self.viewport3d.set_frame(rgba_u8)
        w, h = tex_resolution
        if elapsed_ms is not None:
            self.telemetry_badge.setText(f"3D PBR · {w}×{h} · {elapsed_ms:.1f} ms")
        else:
            self.telemetry_badge.setText(f"3D PBR · {w}×{h}")

    def set_time_display(self, t: float) -> None:
        """Update timeline scrub slider & readout programmatically without re-emitting scrub."""
        self._syncing_time = True
        try:
            wrapped = float(t) % 1.0
            self.time_slider.setValue(int(round(wrapped * 999.0)))
            self.time_readout.setText(f"{wrapped:.3f}")
        finally:
            self._syncing_time = False

    def set_playing_state(self, playing: bool) -> None:
        self.play_btn.blockSignals(True)
        self.play_btn.setChecked(playing)
        self.play_btn.setText(tr("btn_pause") if playing else tr("btn_play"))
        self.play_btn.blockSignals(False)

    def _on_play_toggled(self, checked: bool) -> None:
        self.play_btn.setText(tr("btn_pause") if checked else tr("btn_play"))
        self.playback_toggled.emit(checked)

    def _on_time_slider_changed(self, val: int) -> None:
        t = val / 1000.0
        self.time_readout.setText(f"{t:.3f}")
        if self._syncing_time:
            return
        self.time_scrubbed.emit(t)

    def _on_seam_toggled(self, checked: bool) -> None:
        self.canvas.set_show_seam_guides(checked)

    def _on_nearest_toggled(self, checked: bool) -> None:
        self.canvas.set_nearest_filter(checked)

    def _on_zoom_changed(self, zoom: float) -> None:
        self.zoom_label.setText(f"{int(round(zoom * 100))}%")
