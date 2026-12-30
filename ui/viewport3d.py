"""Interactive 3D PBR Sphere/Cube Preview Widget with Orbit Camera & Rotatable Light."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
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
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.mesh_loader import MeshData
from core.preview3d import Preview3DState, PreviewMesh
from ui.i18n import tr
from ui.theme import COLORS, mono_font


class _Canvas3D(QWidget):
    """Interactive mouse-orbit & light-angle surface backed by PBRPreviewRenderer."""

    interaction_changed = Signal()
    resized = Signal(int, int)

    def __init__(self, state: Preview3DState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.setMinimumSize(320, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self._pixmap: QPixmap | None = None
        self._custom_mesh_label: str = ""
        self._drag_mode: str | None = None  # "orbit" | "light"
        self._last_pos: QPointF = QPointF()

    def set_custom_mesh_label(self, label: str) -> None:
        self._custom_mesh_label = label
        self.update()

    def set_frame(self, rgba_u8: np.ndarray) -> None:
        h, w, _ = rgba_u8.shape
        buf = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
        qimg = QImage(buf.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.resized.emit(max(64, self.width()), max(64, self.height()))

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COLORS["bg_void"]))

        if self._pixmap is not None and not self._pixmap.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(self.rect(), self._pixmap)

        # Compact bottom-left MKC interaction & light readout HUD
        if self.state.mesh == PreviewMesh.CUSTOM and self._custom_mesh_label:
            mesh_lbl = self._custom_mesh_label
        elif self.state.mesh == PreviewMesh.CUBE:
            mesh_lbl = tr("mesh_cube")
        else:
            mesh_lbl = tr("mesh_sphere")
        hud = tr(
            "hud_3d",
            mesh=mesh_lbl,
            az=int(round(self.state.light_azimuth)) % 360,
            el=int(round(self.state.light_elevation)),
        )
        painter.setFont(mono_font(8))
        fm = painter.fontMetrics()
        text_w = fm.horizontalAdvance(hud)
        hud_rect = QRect(12, self.height() - 30, min(self.width() - 24, text_w + 18), 22)
        painter.fillRect(hud_rect, QColor(8, 9, 13, 215))
        painter.setPen(QPen(QColor(COLORS["border_strong"]), 1.0))
        painter.drawRect(hud_rect)
        painter.setPen(QColor(COLORS["text_secondary"]))
        painter.drawText(
            hud_rect.adjusted(9, 0, -9, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            hud,
        )
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton or (
            event.button() == Qt.MouseButton.LeftButton
            and bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            self._drag_mode = "light"
            self._last_pos = event.position()
            self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
            self._last_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode is None:
            super().mouseMoveEvent(event)
            return

        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        if self._drag_mode == "orbit":
            self.state.cam_yaw = (self.state.cam_yaw - dx * 0.45) % 360.0
            self.state.cam_pitch = max(-78.0, min(78.0, self.state.cam_pitch + dy * 0.35))
        elif self._drag_mode == "light":
            self.state.light_azimuth = (self.state.light_azimuth + dx * 0.55) % 360.0
            self.state.light_elevation = max(-55.0, min(82.0, self.state.light_elevation - dy * 0.4))

        self.interaction_changed.emit()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode is not None:
            self._drag_mode = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.90 if delta > 0 else 1.11
        self.state.cam_distance = max(1.7, min(6.5, self.state.cam_distance * factor))
        self.interaction_changed.emit()

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        defaults = Preview3DState(mesh=self.state.mesh, uv_repeat=self.state.uv_repeat)
        self.state.cam_yaw = defaults.cam_yaw
        self.state.cam_pitch = defaults.cam_pitch
        self.state.cam_distance = defaults.cam_distance
        self.state.light_azimuth = defaults.light_azimuth
        self.state.light_elevation = defaults.light_elevation
        self.interaction_changed.emit()


class Viewport3DWidget(QWidget):
    """3D PBR preview panel combining Mesh/UV/Light controls & .OBJ/.GLB drag-drop."""

    state_changed = Signal()
    custom_mesh_requested = Signal(str)  # local .obj / .glb path

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.state = Preview3DState()
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Compact 3D control sub-bar
        bar = QFrame()
        bar.setStyleSheet(
            f"background-color: {COLORS['bg_panel']}; "
            f"border-bottom: 1px solid {COLORS['border_subtle']};"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(6)

        self.mesh_lbl = QLabel(tr("lbl_model"))
        self.mesh_lbl.setProperty("role", "mono-muted")
        layout.addWidget(self.mesh_lbl)

        self._mesh_group = QButtonGroup(self)
        self._mesh_group.setExclusive(True)

        self.sphere_btn = QPushButton(tr("btn_sphere"))
        self.sphere_btn.setCheckable(True)
        self.sphere_btn.setChecked(True)
        self.sphere_btn.setProperty("variant", "pill")
        self.sphere_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sphere_btn.clicked.connect(lambda: self.set_mesh(PreviewMesh.SPHERE))
        self._mesh_group.addButton(self.sphere_btn)
        layout.addWidget(self.sphere_btn)

        self.cube_btn = QPushButton(tr("btn_cube"))
        self.cube_btn.setCheckable(True)
        self.cube_btn.setProperty("variant", "pill")
        self.cube_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cube_btn.clicked.connect(lambda: self.set_mesh(PreviewMesh.CUBE))
        self._mesh_group.addButton(self.cube_btn)
        layout.addWidget(self.cube_btn)

        self.custom_btn = QPushButton(tr("btn_custom_mesh"))
        self.custom_btn.setCheckable(True)
        self.custom_btn.setEnabled(False)
        self.custom_btn.setProperty("variant", "pill")
        self.custom_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.custom_btn.setToolTip(tr("tip_custom_mesh"))
        self.custom_btn.clicked.connect(lambda: self.set_mesh(PreviewMesh.CUSTOM))
        self._mesh_group.addButton(self.custom_btn)
        layout.addWidget(self.custom_btn)

        self.load_mesh_btn = QPushButton("+ .OBJ/.GLB")
        self.load_mesh_btn.setProperty("variant", "tool")
        self.load_mesh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_mesh_btn.setToolTip(tr("tip_load_mesh"))
        self.load_mesh_btn.clicked.connect(self._browse_mesh)
        layout.addWidget(self.load_mesh_btn)

        uv_lbl = QLabel("UV:")
        uv_lbl.setProperty("role", "mono-muted")
        uv_lbl.setStyleSheet("padding-left: 8px; background: transparent;")
        layout.addWidget(uv_lbl)

        self._uv_group = QButtonGroup(self)
        self._uv_group.setExclusive(True)
        self._uv_buttons: dict[int, QPushButton] = {}
        for rep in (1, 2, 3):
            btn = QPushButton(f"{rep}×")
            btn.setCheckable(True)
            btn.setChecked(rep == 1)
            btn.setProperty("variant", "pill")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, r=rep: self.set_uv_repeat(float(r)))
            self._uv_group.addButton(btn)
            self._uv_buttons[rep] = btn
            layout.addWidget(btn)

        layout.addStretch(1)

        self.light_lbl = QLabel(tr("lbl_light_angle"))
        self.light_lbl.setProperty("role", "mono-muted")
        layout.addWidget(self.light_lbl)

        self.light_slider = QSlider(Qt.Orientation.Horizontal)
        self.light_slider.setRange(0, 360)
        self.light_slider.setValue(int(round(self.state.light_azimuth)))
        self.light_slider.setFixedWidth(130)
        self.light_slider.setToolTip(tr("tip_light_slider"))
        self.light_slider.valueChanged.connect(self._on_light_slider_changed)
        layout.addWidget(self.light_slider)

        self.light_angle_badge = QLabel(f"{int(round(self.state.light_azimuth))}°")
        self.light_angle_badge.setProperty("role", "badge")
        self.light_angle_badge.setMinimumWidth(42)
        self.light_angle_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.light_angle_badge)

        self.reset_btn = QPushButton(tr("btn_reset"))
        self.reset_btn.setProperty("variant", "tool")
        self.reset_btn.setToolTip(tr("tip_reset_3d"))
        self.reset_btn.clicked.connect(self.reset_camera_and_light)
        layout.addWidget(self.reset_btn)

        root.addWidget(bar)

        self.canvas = _Canvas3D(self.state)
        self.canvas.interaction_changed.connect(self._on_canvas_interaction)
        self.canvas.resized.connect(lambda _w, _h: self.state_changed.emit())
        root.addWidget(self.canvas, 1)

    @property
    def render_size(self) -> tuple[int, int]:
        return (max(256, self.canvas.width()), max(256, self.canvas.height()))

    def set_frame(self, rgba_u8: np.ndarray) -> None:
        self.canvas.set_frame(rgba_u8)

    def set_mesh(self, mesh: PreviewMesh) -> None:
        self.state.mesh = mesh
        self.sphere_btn.setChecked(mesh == PreviewMesh.SPHERE)
        self.cube_btn.setChecked(mesh == PreviewMesh.CUBE)
        self.custom_btn.setChecked(mesh == PreviewMesh.CUSTOM)
        self.state_changed.emit()

    def set_custom_mesh_info(self, mesh: MeshData) -> None:
        self.custom_btn.setEnabled(True)
        short_name = mesh.name[:14]
        self.custom_btn.setText(short_name)
        self.custom_btn.setToolTip(
            f"{mesh.name} ({mesh.vertex_count:,} tepe, {mesh.triangle_count:,} üçgen)"
        )
        self.canvas.set_custom_mesh_label(f"{mesh.name.upper()} ({mesh.triangle_count:,} △)")
        self.set_mesh(PreviewMesh.CUSTOM)

    def retranslate_ui(self) -> None:
        self.mesh_lbl.setText(tr("lbl_model"))
        self.sphere_btn.setText(tr("btn_sphere"))
        self.cube_btn.setText(tr("btn_cube"))
        if not self.custom_btn.isEnabled():
            self.custom_btn.setText(tr("btn_custom_mesh"))
            self.custom_btn.setToolTip(tr("tip_custom_mesh"))
        self.load_mesh_btn.setToolTip(tr("tip_load_mesh"))
        self.light_lbl.setText(tr("lbl_light_angle"))
        self.light_slider.setToolTip(tr("tip_light_slider"))
        self.reset_btn.setText(tr("btn_reset"))
        self.reset_btn.setToolTip(tr("tip_reset_3d"))
        self.canvas.update()

    def _browse_mesh(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("dlg_pick_mesh"),
            "",
            "3D Models (*.obj *.glb);;Wavefront OBJ (*.obj);;glTF Binary (*.glb)",
        )
        if path:
            self.custom_mesh_requested.emit(path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in (".obj", ".glb"):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in (".obj", ".glb"):
                self.custom_mesh_requested.emit(url.toLocalFile())
                event.acceptProposedAction()
                return
        event.ignore()

    def set_uv_repeat(self, repeat: float) -> None:
        self.state.uv_repeat = float(repeat)
        rep_int = int(round(repeat))
        for r, btn in self._uv_buttons.items():
            btn.setChecked(r == rep_int)
        self.state_changed.emit()

    def set_light_azimuth(self, degrees: float) -> None:
        deg = float(degrees) % 360.0
        self.state.light_azimuth = deg
        self._sync_light_controls()
        self.state_changed.emit()

    def reset_camera_and_light(self) -> None:
        defaults = Preview3DState(mesh=self.state.mesh, uv_repeat=self.state.uv_repeat)
        self.state.cam_yaw = defaults.cam_yaw
        self.state.cam_pitch = defaults.cam_pitch
        self.state.cam_distance = defaults.cam_distance
        self.state.light_azimuth = defaults.light_azimuth
        self.state.light_elevation = defaults.light_elevation
        self._sync_light_controls()
        self.state_changed.emit()

    def _sync_light_controls(self) -> None:
        self._syncing = True
        try:
            deg = int(round(self.state.light_azimuth)) % 360
            self.light_slider.setValue(deg)
            self.light_angle_badge.setText(f"{deg}°")
        finally:
            self._syncing = False

    def _on_light_slider_changed(self, value: int) -> None:
        self.light_angle_badge.setText(f"{value % 360}°")
        if self._syncing:
            return
        self.state.light_azimuth = float(value % 360)
        self.state_changed.emit()

    def _on_canvas_interaction(self) -> None:
        self._sync_light_controls()
        self.state_changed.emit()
