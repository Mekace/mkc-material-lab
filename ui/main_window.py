"""Main Window for MKC's Material Lab (2D, 3x3 Tiling, PBR Derivation & 3D Preview)."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeySequence,
    QPainter,
    QUndoStack,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from core.engine import ComputeEngine
from core.layer import Layer, LayerStack
from core.mesh_loader import MeshData, MeshLoadError, load_mesh_file
from core.palette import BUILTIN_RAMPS, PaletteFileError, load_palette_file
from core.pbr import PBRChannel, PBRMapSet, PBRSettings
from core.presets import MaterialPreset, delete_user_preset, save_user_preset
from core.preview3d import PBRPreviewRenderer
from core.project import (
    APP_TITLE,
    ProjectDocument,
    ProjectFileError,
    create_default_project,
    load_project,
    save_project,
)
from core.schema import LAYER_REGISTRY, BlendMode, LayerCategory
from core.svg_loader import register_svg_rasterizer
from ui.batch_dialog import BatchSeedDialog
from ui.export_dialog import ExportDialog
from ui.flipbook_dialog import FlipbookDialog
from ui.inspector_panel import InspectorPanel
from ui.layer_panel import LayerPanel
from ui.theme import COLORS, mkc_app_icon, mkc_logo_pixmap
from ui.undo import (
    DocumentSnapshotCommand,
    LayerPropertyCommand,
    PBRSettingsCommand,
    apply_property_to_layer,
)
from ui.viewport import TextureViewport, ViewportMode


def _qtsvg_rasterize(path: Path, width: int, height: int) -> np.ndarray:
    """In-process high-res QtSvg rasterizer registered by the GUI layer."""
    renderer = QSvgRenderer(str(path))
    if not renderer.isValid():
        raise ValueError(f"Invalid SVG document: {path}")

    img = QImage(width, height, QImage.Format.Format_RGBA8888)
    img.fill(Qt.GlobalColor.transparent)
    default_size = renderer.defaultSize()
    if default_size.width() > 0 and default_size.height() > 0:
        scale = min(width / float(default_size.width()), height / float(default_size.height()))
        rw = default_size.width() * scale
        rh = default_size.height() * scale
        target = QRectF((width - rw) * 0.5, (height - rh) * 0.5, rw, rh)
    else:
        target = QRectF(0.0, 0.0, float(width), float(height))

    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, target)
    painter.end()

    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((height, width, 4)).copy()
    return arr.astype(np.float32) / 255.0


class MainWindow(QMainWindow):
    """MKC's Material Lab Space-Black / Burnt-Orange main application window."""

    def __init__(
        self,
        document: ProjectDocument | None = None,
        engine: ComputeEngine | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(1160, 720)
        self.resize(1460, 880)
        self.setAcceptDrops(True)
        register_svg_rasterizer(_qtsvg_rasterize)

        icon = mkc_app_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)

        self.document: ProjectDocument = document or create_default_project()
        self.pbr_settings: PBRSettings = PBRSettings.from_dict(
            self.document.metadata.get("pbr")
        )
        self.engine: ComputeEngine = engine or ComputeEngine(
            resolution=self.document.stack.resolution,
            enable_checkpoints=True,
        )
        self._owns_engine: bool = engine is None
        self.preview3d: PBRPreviewRenderer = PBRPreviewRenderer(
            self.engine.gl_context,
            self.engine.shader_loader,
            width=640,
            height=640,
        )

        self._selected_layer_id: str | None = (
            self.document.stack.layers[-1].id if len(self.document.stack) > 0 else None
        )
        self._modified: bool = False
        self._skip_close_prompt: bool = False
        self._closed: bool = False
        self._applying_undo: bool = False

        # Phase 7: QUndoStack Undo / Redo history manager
        self.undo_stack = QUndoStack(self)
        self.undo_stack.setUndoLimit(200)

        # PBR dirty cache: orbiting camera/light in 3D reuses GPU PBR textures directly
        self._pbr_dirty: bool = True
        self._cached_pbr_maps: PBRMapSet | None = None

        # Phase 6: Seamless u_time animation playback controller
        self._anim_time: float = 0.0
        self._anim_fps: int = 24
        self._anim_loop_seconds: float = 2.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(int(round(1000.0 / self._anim_fps)))
        self._anim_timer.timeout.connect(self._on_anim_tick)

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(0)
        self._render_timer.timeout.connect(self.render_now)

        self._build_ui()
        self.layer_panel.preset_panel.bind_engine(self.engine)
        self._build_menus()
        self._connect_signals()
        self._sync_all_panels()
        self._update_window_title()
        self.render_now()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # MKC Brand Header Ribbon
        header = QFrame()
        header.setStyleSheet(
            f"background-color: {COLORS['bg_void']}; "
            f"border-bottom: 1px solid {COLORS['border_subtle']};"
        )
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(12, 7, 12, 7)
        h_layout.setSpacing(10)

        logo_label = QLabel()
        logo_label.setStyleSheet("background: transparent;")
        logo_pix = mkc_logo_pixmap(height=18)
        if not logo_pix.isNull():
            logo_label.setPixmap(logo_pix)
        else:
            logo_label.setText("◆")
            logo_label.setStyleSheet(
                f"color: {COLORS['accent']}; font-size: 14px; background: transparent;"
            )
        h_layout.addWidget(logo_label)

        brand = QLabel("MKC'S MATERIAL LAB")
        brand.setProperty("role", "brand")
        h_layout.addWidget(brand)

        self.project_badge = QLabel(self.document.name)
        self.project_badge.setProperty("role", "badge")
        h_layout.addWidget(self.project_badge)

        h_layout.addStretch(1)

        btn_new = QPushButton("Yeni")
        btn_new.setProperty("variant", "tool")
        btn_new.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_new.clicked.connect(self.action_new_project)
        h_layout.addWidget(btn_new)

        btn_open = QPushButton("Aç (.json)")
        btn_open.setProperty("variant", "tool")
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.clicked.connect(self.action_open_project)
        h_layout.addWidget(btn_open)

        btn_save = QPushButton("Kaydet")
        btn_save.setProperty("variant", "tool")
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.clicked.connect(self.action_save_project)
        h_layout.addWidget(btn_save)

        btn_export = QPushButton("Dışa Aktar...")
        btn_export.setProperty("variant", "primary")
        btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_export.clicked.connect(self.action_open_export_dialog)
        h_layout.addWidget(btn_export)

        root.addWidget(header)

        # 3-column MKC Workstation Splitter
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)

        self.layer_panel = LayerPanel()
        self.viewport = TextureViewport()
        self.inspector_panel = InspectorPanel()

        self.splitter.addWidget(self.layer_panel)
        self.splitter.addWidget(self.viewport)
        self.splitter.addWidget(self.inspector_panel)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([285, 845, 330])

        root.addWidget(self.splitter, 1)
        self.setCentralWidget(central)

        status = QStatusBar()
        status.setSizeGripEnabled(False)
        self.setStatusBar(status)

        info = self.engine.context_info
        short_gpu = info["renderer"].split("/")[0].strip()
        short_gl = info["version"].split()[0].strip()
        self.gpu_status_label = QLabel(
            f" GPU: {short_gpu} · GL {short_gl} ({info['backend'].upper()})"
        )
        self.gpu_status_label.setProperty("role", "mono-muted")
        status.addWidget(self.gpu_status_label)

        self.cache_status_label = QLabel("Hazır")
        self.cache_status_label.setProperty("role", "mono")
        self.cache_status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cache_status_label.setMinimumWidth(340)
        self.cache_status_label.setStyleSheet(
            f"color: {COLORS['status_ok']}; padding-right: 12px; background: transparent;"
        )
        status.addPermanentWidget(self.cache_status_label)

    def _build_menus(self) -> None:
        menu_bar = self.menuBar()

        # Dosya (File)
        file_menu = menu_bar.addMenu("Dosya")

        act_new = QAction("Yeni Proje", self)
        act_new.setShortcut(QKeySequence.StandardKey.New)
        act_new.triggered.connect(self.action_new_project)
        file_menu.addAction(act_new)

        act_open = QAction("Proje Aç (.json)...", self)
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self.action_open_project)
        file_menu.addAction(act_open)

        file_menu.addSeparator()

        act_save = QAction("Kaydet", self)
        act_save.setShortcut(QKeySequence.StandardKey.Save)
        act_save.triggered.connect(self.action_save_project)
        file_menu.addAction(act_save)

        act_save_as = QAction("Farklı Kaydet...", self)
        act_save_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        act_save_as.triggered.connect(self.action_save_project_as)
        file_menu.addAction(act_save_as)

        file_menu.addSeparator()

        act_export_dialog = QAction("Dışa Aktar (Channel Packer & Formatlar)...", self)
        act_export_dialog.setShortcut(QKeySequence("Ctrl+E"))
        act_export_dialog.triggered.connect(self.action_open_export_dialog)
        file_menu.addAction(act_export_dialog)

        act_batch = QAction("Toplu Varyasyon (Batch Seed)...", self)
        act_batch.setShortcut(QKeySequence("Ctrl+B"))
        act_batch.triggered.connect(self.action_open_batch_dialog)
        file_menu.addAction(act_batch)

        act_flipbook = QAction("Flipbook / Sprite Sheet Dışa Aktar...", self)
        act_flipbook.setShortcut(QKeySequence("Ctrl+Shift+F"))
        act_flipbook.triggered.connect(self.action_open_flipbook_dialog)
        file_menu.addAction(act_flipbook)

        act_export = QAction("Hızlı PNG Kaydet...", self)
        act_export.setShortcut(QKeySequence("Ctrl+Shift+E"))
        act_export.triggered.connect(self.action_export_png)
        file_menu.addAction(act_export)

        file_menu.addSeparator()

        act_quit = QAction("Çıkış", self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        # Düzenle (Edit — Undo / Redo)
        edit_menu = menu_bar.addMenu("Düzenle")

        self.act_undo = self.undo_stack.createUndoAction(self, "Geri Al")
        self.act_undo.setShortcuts([QKeySequence.StandardKey.Undo, QKeySequence("Ctrl+Z")])
        edit_menu.addAction(self.act_undo)

        self.act_redo = self.undo_stack.createRedoAction(self, "İleri Al")
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        edit_menu.addAction(self.act_redo)

        # Katman (Layer)
        layer_menu = menu_bar.addMenu("Katman")
        gen_submenu = layer_menu.addMenu("Üreteç Ekle")
        filter_submenu = layer_menu.addMenu("Filtre Ekle")
        for type_id, spec in LAYER_REGISTRY.items():
            act_add = QAction(spec.display_name, self)
            act_add.triggered.connect(lambda _checked=False, tid=type_id: self._on_layer_added(tid))
            if spec.category == LayerCategory.FILTER:
                filter_submenu.addAction(act_add)
            else:
                gen_submenu.addAction(act_add)

        layer_menu.addSeparator()

        act_dup = QAction("Seçili Katmanı Çoğalt", self)
        act_dup.setShortcut(QKeySequence("Ctrl+D"))
        act_dup.triggered.connect(
            lambda: self._selected_layer_id and self._on_layer_duplicated(self._selected_layer_id)
        )
        layer_menu.addAction(act_dup)

        act_del = QAction("Seçili Katmanı Sil", self)
        act_del.setShortcut(QKeySequence("Delete"))
        act_del.triggered.connect(
            lambda: self._selected_layer_id and self._on_layer_removed(self._selected_layer_id)
        )
        layer_menu.addAction(act_del)

        # Görünüm (View)
        view_menu = menu_bar.addMenu("Görünüm")

        act_single = QAction("2D Tekli", self)
        act_single.setShortcut(QKeySequence("1"))
        act_single.triggered.connect(lambda: self.viewport.set_mode(ViewportMode.SINGLE_2D))
        view_menu.addAction(act_single)

        act_tiling = QAction("2D 3×3 Tiling", self)
        act_tiling.setShortcut(QKeySequence("2"))
        act_tiling.triggered.connect(lambda: self.viewport.set_mode(ViewportMode.TILING_3X3))
        view_menu.addAction(act_tiling)

        act_3d = QAction("3D PBR Önizleme", self)
        act_3d.setShortcut(QKeySequence("3"))
        act_3d.triggered.connect(lambda: self.viewport.set_mode(ViewportMode.PBR_3D))
        view_menu.addAction(act_3d)

        view_menu.addSeparator()

        act_seam = QAction("Dikiş Çizgilerini Aç/Kapat", self)
        act_seam.setShortcut(QKeySequence("G"))
        act_seam.triggered.connect(self.viewport.toggle_seam_guides)
        view_menu.addAction(act_seam)

        act_fit = QAction("Görünümü Sığdır / Sıfırla", self)
        act_fit.setShortcut(QKeySequence("F"))
        act_fit.triggered.connect(self.viewport.fit_to_view)
        view_menu.addAction(act_fit)

    def _connect_signals(self) -> None:
        self.layer_panel.layer_selected.connect(self._on_layer_selected)
        self.layer_panel.layer_added.connect(self._on_layer_added)
        self.layer_panel.layer_removed.connect(self._on_layer_removed)
        self.layer_panel.layer_duplicated.connect(self._on_layer_duplicated)
        self.layer_panel.layer_order_changed.connect(self._on_layer_order_changed)
        self.layer_panel.layer_move_requested.connect(self._on_layer_move_requested)
        self.layer_panel.layer_visibility_changed.connect(self._on_layer_visibility_changed)
        self.layer_panel.layer_blend_changed.connect(self._on_layer_blend_changed)
        self.layer_panel.layer_opacity_changed.connect(self._on_layer_opacity_changed)
        self.layer_panel.layer_height_contrast_changed.connect(
            self._on_layer_height_contrast_changed
        )
        self.layer_panel.preset_applied.connect(self.apply_preset)
        self.layer_panel.save_preset_requested.connect(self.action_save_current_as_preset)
        self.layer_panel.preset_deleted.connect(self._on_preset_deleted)

        self.viewport.mode_changed.connect(self._on_viewport_mode_changed)
        self.viewport.channel_changed.connect(self._on_viewport_channel_changed)
        self.viewport.preview3d_changed.connect(self._on_preview3d_changed)
        self.viewport.custom_mesh_requested.connect(self._on_custom_mesh_requested)
        self.viewport.playback_toggled.connect(self._on_playback_toggled)
        self.viewport.time_scrubbed.connect(self._on_time_scrubbed)
        self.viewport.fps_changed.connect(self._on_fps_changed)
        self.viewport.flipbook_requested.connect(self.action_open_flipbook_dialog)

        self.inspector_panel.param_changed.connect(self._on_param_changed)
        self.inspector_panel.custom_uniform_changed.connect(self._on_custom_uniform_changed)
        self.inspector_panel.custom_shader_reload_requested.connect(
            self._on_custom_shader_reload
        )
        self.inspector_panel.seed_changed.connect(self._on_seed_changed)
        self.inspector_panel.name_changed.connect(self._on_name_changed)
        self.inspector_panel.reset_params_requested.connect(self._on_reset_params)
        self.inspector_panel.pbr_settings_changed.connect(self._on_pbr_settings_changed)
        self.inspector_panel.resolution_changed.connect(self._on_resolution_changed)
        self.inspector_panel.export_dialog_requested.connect(self.action_open_export_dialog)
        self.inspector_panel.batch_seed_requested.connect(self.action_open_batch_dialog)
        self.inspector_panel.export_png_requested.connect(self.action_export_png)

    # --- Synchronization & Rendering ---

    def _current_layer(self) -> Layer | None:
        if not self._selected_layer_id:
            return None
        try:
            return self.document.stack.get_by_id(self._selected_layer_id)
        except KeyError:
            return None

    def _inspect_current_layer(self) -> None:
        layer = self._current_layer()
        status = None
        if layer is not None and layer.layer_type == "custom_glsl":
            status = self.engine.compile_custom_shader(layer, force_reload=False)
        self.inspector_panel.inspect_layer(layer, custom_shader_status=status)

    def _sync_all_panels(self) -> None:
        layers = self.document.stack.layers
        if self._selected_layer_id and not any(l.id == self._selected_layer_id for l in layers):
            self._selected_layer_id = layers[-1].id if layers else None

        self.layer_panel.refresh(self.document.stack, self._selected_layer_id)
        self.inspector_panel.set_resolution(self.document.stack.resolution)
        self.inspector_panel.set_pbr_settings(self.pbr_settings)
        self.inspector_panel.set_active_channel(self.viewport.active_channel)
        self._inspect_current_layer()

    def _mark_modified(self, modified: bool = True) -> None:
        self._modified = modified
        self._update_window_title()

    def _update_window_title(self) -> None:
        star = "*" if self._modified else ""
        self.setWindowTitle(f"{APP_TITLE} — {self.document.name}{star}")
        self.project_badge.setText(f"{self.document.name}{star}")

    def schedule_render(self, *, mark_pbr_dirty: bool = True) -> None:
        """Schedule a coalesced real-time GPU evaluation on the next event tick."""
        if mark_pbr_dirty:
            self._pbr_dirty = True
        if not self._render_timer.isActive():
            self._render_timer.start()

    def render_now(self) -> None:
        """Synchronously evaluate LayerStack, derive PBR maps if needed, and update Viewport."""
        if self._render_timer.isActive():
            self._render_timer.stop()

        t0 = time.perf_counter()
        mode = self.viewport.mode
        channel = self.viewport.active_channel

        if mode == ViewportMode.PBR_3D:
            if (
                self._pbr_dirty
                or self._cached_pbr_maps is None
                or self.document.stack.first_dirty_index() is not None
            ):
                self._cached_pbr_maps = self.engine.derive_pbr(
                    self.document.stack, self.pbr_settings, time=self._anim_time
                )
                self._pbr_dirty = False
            w3d, h3d = self.viewport.viewport3d.render_size
            frame = self.preview3d.render(
                self._cached_pbr_maps,
                self.viewport.viewport3d.state,
                normal_flip_y=self.pbr_settings.normal_flip_y,
                width=w3d,
                height=h3d,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.viewport.update_3d_frame(
                frame,
                self.document.stack.resolution,
                elapsed_ms=elapsed_ms,
            )
        else:
            if channel == PBRChannel.COMPOSITE:
                rgba32f = self.engine.render_to_numpy(self.document.stack, time=self._anim_time)
            else:
                if (
                    self._pbr_dirty
                    or self._cached_pbr_maps is None
                    or self.document.stack.first_dirty_index() is not None
                ):
                    self._cached_pbr_maps = self.engine.derive_pbr(
                        self.document.stack, self.pbr_settings, time=self._anim_time
                    )
                    self._pbr_dirty = False
                rgba32f = self._cached_pbr_maps.get(channel).read_numpy(flip_y=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.viewport.update_image(rgba32f, elapsed_ms=elapsed_ms)

        stats = self.engine.last_stats
        if stats is not None:
            hit_tag = "CACHE HIT" if stats.cache_hit_full else "GPU"
            self.cache_status_label.setText(
                f"{hit_tag} · Gen: {stats.generator_passes} | "
                f"Blend: {stats.blend_passes} | Atlanan: {stats.skipped_layers} | "
                f"{elapsed_ms:.1f} ms"
            )

    # --- Viewport & PBR Handlers ---

    def _on_viewport_mode_changed(self, mode: ViewportMode) -> None:
        if mode == ViewportMode.PBR_3D:
            self.inspector_panel.set_active_channel(PBRChannel.COMPOSITE)
        else:
            self.inspector_panel.set_active_channel(self.viewport.active_channel)
        self.render_now()

    def _on_viewport_channel_changed(self, channel: PBRChannel) -> None:
        self.inspector_panel.set_active_channel(channel)
        self.render_now()

    def _on_preview3d_changed(self) -> None:
        if self.viewport.mode == ViewportMode.PBR_3D:
            # Pure camera/light/mesh orbit: reuse GPU PBR textures without recomputing layers
            self.schedule_render(mark_pbr_dirty=False)

    def _on_pbr_settings_changed(self, settings: PBRSettings) -> None:
        if self._applying_undo:
            return
        before_dict = self.pbr_settings.to_dict()
        after_dict = settings.to_dict()
        if before_dict == after_dict:
            return
        self.undo_stack.push(
            PBRSettingsCommand(
                self,
                "PBR Ayarları",
                before_pbr=before_dict,
                after_pbr=after_dict,
            )
        )

    # --- Undo / Redo Internal State Applicators ---

    def _apply_document_snapshot(
        self,
        new_stack: LayerStack,
        selected_layer_id: str | None,
        new_pbr: PBRSettings | None = None,
        *,
        switch_inspector_to_layer: bool = False,
    ) -> None:
        self._applying_undo = True
        try:
            self.document.stack = new_stack
            self._selected_layer_id = selected_layer_id
            if new_pbr is not None:
                self.pbr_settings = new_pbr
                self.document.metadata["pbr"] = new_pbr.to_dict()
            self._mark_modified(True)
            self._sync_all_panels()
            if switch_inspector_to_layer:
                self.inspector_panel.set_active_tab(0)
            self.schedule_render(mark_pbr_dirty=True)
        finally:
            self._applying_undo = False

    def _apply_layer_property(
        self,
        layer_id: str,
        prop_kind: str,
        prop_key: str,
        value: object,
        *,
        full_ui_sync: bool,
    ) -> None:
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        self._applying_undo = True
        try:
            changed = apply_property_to_layer(layer, prop_kind, prop_key, value)
            if not changed and not full_ui_sync:
                return
            self._mark_modified(True)
            if layer.layer_type == "custom_glsl" and prop_kind == "param" and prop_key == "shader_path":
                self.engine.reload_custom_shader(layer)
                self._inspect_current_layer()
            elif full_ui_sync:
                self._selected_layer_id = layer_id
                self._sync_all_panels()
            else:
                if prop_kind == "enabled":
                    self.layer_panel.refresh(self.document.stack, self._selected_layer_id)
                elif prop_kind in ("blend", "opacity", "seed", "name"):
                    self.layer_panel.update_layer_badge(layer)
            self.schedule_render(mark_pbr_dirty=True)
        finally:
            self._applying_undo = False

    def _apply_pbr_settings_state(
        self,
        settings: PBRSettings,
        *,
        sync_ui: bool,
    ) -> None:
        self._applying_undo = True
        try:
            self.pbr_settings = settings
            self.document.metadata["pbr"] = settings.to_dict()
            self._mark_modified(True)
            if sync_ui:
                self.inspector_panel.set_pbr_settings(settings)
            self.schedule_render(mark_pbr_dirty=True)
        finally:
            self._applying_undo = False

    # --- Layer Mutation Handlers ---

    def _on_layer_selected(self, layer_id: str) -> None:
        self._selected_layer_id = layer_id
        layer = self._current_layer()
        layers = self.document.stack.layers
        visual_row = -1
        for r, item_layer in enumerate(reversed(layers)):
            if item_layer.id == layer_id:
                visual_row = r
                break
        self.layer_panel._syncing = True
        try:
            self.layer_panel._sync_compositing_controls(layer, len(layers), visual_row)
        finally:
            self.layer_panel._syncing = False
        self._inspect_current_layer()

    def _on_layer_added(self, layer_type: str) -> None:
        if self._applying_undo:
            return
        before_stack = self.document.stack.to_dict()
        before_sel = self._selected_layer_id

        work = LayerStack.from_dict(before_stack)
        count = len(work) + 1
        spec = LAYER_REGISTRY[layer_type]
        is_normal_default = (
            count == 1
            or layer_type in ("image_input", "svg_mask", "custom_glsl")
            or spec.category == LayerCategory.FILTER
        )
        new_layer = Layer(
            layer_type,
            name=f"{spec.display_name} {count}",
            blend_mode=BlendMode.NORMAL if is_normal_default else BlendMode.OVERLAY,
            opacity=1.0 if is_normal_default else 0.75,
            seed=42 + count * 17,
        )
        work.add_layer(new_layer)
        self.undo_stack.push(
            DocumentSnapshotCommand(
                self,
                f"Katman Ekle: {spec.display_name}",
                before_stack=before_stack,
                after_stack=work.to_dict(),
                before_selected_id=before_sel,
                after_selected_id=new_layer.id,
                switch_inspector_to_layer=True,
            )
        )

    def _on_layer_duplicated(self, layer_id: str) -> None:
        if self._applying_undo:
            return
        before_stack = self.document.stack.to_dict()
        before_sel = self._selected_layer_id
        work = LayerStack.from_dict(before_stack)
        try:
            source = work.get_by_id(layer_id)
        except KeyError:
            return

        data = source.to_dict()
        data.pop("id", None)
        data["name"] = f"{source.name} (Kopya)"
        data["seed"] = source.seed + 1
        cloned = Layer.from_dict(data)

        layers = work.layers
        insert_idx = next((i for i, l in enumerate(layers) if l.id == layer_id), len(layers) - 1) + 1
        work.add_layer(cloned, index=insert_idx)
        self.undo_stack.push(
            DocumentSnapshotCommand(
                self,
                f"Katmanı Çoğalt: {source.name}",
                before_stack=before_stack,
                after_stack=work.to_dict(),
                before_selected_id=before_sel,
                after_selected_id=cloned.id,
            )
        )

    def _on_layer_removed(self, layer_id: str) -> None:
        if self._applying_undo:
            return
        before_stack = self.document.stack.to_dict()
        before_sel = self._selected_layer_id
        work = LayerStack.from_dict(before_stack)
        layers = work.layers
        idx = next((i for i, l in enumerate(layers) if l.id == layer_id), -1)
        if idx < 0:
            return
        removed = work.remove_layer(idx)
        remaining = work.layers
        after_sel = remaining[min(idx, len(remaining) - 1)].id if remaining else None
        self.undo_stack.push(
            DocumentSnapshotCommand(
                self,
                f"Katmanı Sil: {removed.name}",
                before_stack=before_stack,
                after_stack=work.to_dict(),
                before_selected_id=before_sel,
                after_selected_id=after_sel,
            )
        )

    def _on_layer_order_changed(self, new_bottom_to_top_ids: list[str]) -> None:
        if self._applying_undo:
            return
        old_ids = [layer.id for layer in self.document.stack.layers]
        if new_bottom_to_top_ids == old_ids or len(new_bottom_to_top_ids) != len(old_ids):
            self.layer_panel.refresh(self.document.stack, self._selected_layer_id)
            return

        before_stack = self.document.stack.to_dict()
        before_sel = self._selected_layer_id
        work = LayerStack.from_dict(before_stack)
        for target_idx, lid in enumerate(new_bottom_to_top_ids):
            current_ids = [l.id for l in work.layers]
            cur_idx = current_ids.index(lid)
            if cur_idx != target_idx:
                work.move_layer(cur_idx, target_idx)

        self.undo_stack.push(
            DocumentSnapshotCommand(
                self,
                "Katman Sırasını Değiştir",
                before_stack=before_stack,
                after_stack=work.to_dict(),
                before_selected_id=before_sel,
                after_selected_id=before_sel,
            )
        )

    def _on_layer_move_requested(self, layer_id: str, delta: int) -> None:
        if self._applying_undo:
            return
        layers = self.document.stack.layers
        idx = next((i for i, l in enumerate(layers) if l.id == layer_id), -1)
        if idx < 0:
            return
        new_idx = max(0, min(len(layers) - 1, idx + delta))
        if new_idx == idx:
            return
        before_stack = self.document.stack.to_dict()
        before_sel = self._selected_layer_id
        work = LayerStack.from_dict(before_stack)
        work.move_layer(idx, new_idx)
        self.undo_stack.push(
            DocumentSnapshotCommand(
                self,
                "Katmanı Taşı",
                before_stack=before_stack,
                after_stack=work.to_dict(),
                before_selected_id=before_sel,
                after_selected_id=layer_id,
            )
        )

    def _on_layer_visibility_changed(self, layer_id: str, enabled: bool) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        if layer.enabled == bool(enabled):
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"Görünürlük: {layer.name}",
                layer_id=layer_id,
                prop_kind="enabled",
                before_value=layer.enabled,
                after_value=bool(enabled),
                mergeable=False,
            )
        )

    def _on_layer_blend_changed(self, layer_id: str, mode: BlendMode) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        if layer.blend_mode == mode:
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"Blend Modu: {mode.display_name}",
                layer_id=layer_id,
                prop_kind="blend",
                before_value=layer.blend_mode,
                after_value=mode,
                mergeable=False,
            )
        )

    def _on_layer_opacity_changed(self, layer_id: str, opacity: float) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        clamped = max(0.0, min(1.0, float(opacity)))
        if abs(layer.opacity - clamped) < 1e-6:
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"Opaklık: {layer.name}",
                layer_id=layer_id,
                prop_kind="opacity",
                before_value=layer.opacity,
                after_value=clamped,
                mergeable=True,
            )
        )

    def _on_layer_height_contrast_changed(self, layer_id: str, contrast: float) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        clamped = max(0.001, min(1.0, float(contrast)))
        if abs(layer.height_contrast - clamped) < 1e-6:
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"Yükseklik Kontrastı: {layer.name}",
                layer_id=layer_id,
                prop_kind="height_contrast",
                before_value=layer.height_contrast,
                after_value=clamped,
                mergeable=True,
            )
        )

    def _on_param_changed(self, layer_id: str, param_name: str, value: object) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        spec = layer.spec.get_param_spec(param_name)
        coerced = spec.coerce(value)
        before_val = layer.get_param(param_name)
        if before_val == coerced:
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"{layer.name}: {spec.label}",
                layer_id=layer_id,
                prop_kind="param",
                prop_key=param_name,
                before_value=before_val,
                after_value=coerced,
                mergeable=True,
            )
        )

    def _on_custom_uniform_changed(self, layer_id: str, uniform_name: str, value: object) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        status = self.engine.get_custom_shader_status(layer_id)
        default_val = None
        if status is not None:
            for sp in status.uniform_specs:
                if sp.name == uniform_name:
                    default_val = sp.default
                    break
        before_val = layer.get_custom_uniform(uniform_name, default_val)
        if before_val == value:
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"GLSL Uniform: {uniform_name}",
                layer_id=layer_id,
                prop_kind="custom_uniform",
                prop_key=uniform_name,
                before_value=before_val,
                after_value=value,
                mergeable=True,
            )
        )

    def _on_custom_shader_reload(self, layer_id: str) -> None:
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        status = self.engine.reload_custom_shader(layer)
        self._inspect_current_layer()
        self.render_now()
        self.statusBar().showMessage(
            f"GLSL {'derlendi' if status.ok else 'derleme hatası'}: {Path(status.path).name if status.path else 'boş'}",
            4000,
        )

    # --- Phase 6: Animation Playback, Flipbook & Custom 3D Models ---

    def _on_playback_toggled(self, playing: bool) -> None:
        if playing:
            self._anim_timer.start()
        else:
            self._anim_timer.stop()

    def _on_fps_changed(self, fps: int) -> None:
        self._anim_fps = max(1, min(120, int(fps)))
        self._anim_timer.setInterval(max(8, int(round(1000.0 / self._anim_fps))))

    def _on_time_scrubbed(self, t: float) -> None:
        self._anim_time = float(t) % 1.0
        self._pbr_dirty = True
        self.schedule_render()

    def _on_anim_tick(self) -> None:
        step = (1.0 / float(self._anim_fps)) / max(self._anim_loop_seconds, 0.2)
        self._anim_time = (self._anim_time + step) % 1.0
        self.viewport.set_time_display(self._anim_time)
        self._pbr_dirty = True
        self.render_now()

    def create_flipbook_dialog(self, default_dir: Path | None = None) -> FlipbookDialog:
        base_dir = default_dir or (
            self.document.file_path.parent if self.document.file_path else Path.cwd()
        )
        return FlipbookDialog(
            self.engine,
            self.document.stack,
            self.pbr_settings,
            base_name=self.document.name,
            default_dir=base_dir,
            parent=self,
        )

    def action_open_flipbook_dialog(self) -> None:
        dialog = self.create_flipbook_dialog()
        dialog.exec()
        if dialog.last_result is not None:
            res = dialog.last_result
            self.statusBar().showMessage(
                f"Flipbook dışa aktarıldı: {res.frame_count} kare, "
                f"{len(res.files)} dosya ({res.elapsed_ms:.1f} ms)",
                5000,
            )

    def load_custom_mesh(self, path: str | Path) -> MeshData:
        """Load a local .OBJ or .GLB 3D model and display it in 3D PBR preview."""
        mesh = load_mesh_file(path)
        self.preview3d.set_custom_mesh(mesh)
        self.viewport.viewport3d.set_custom_mesh_info(mesh)
        self.viewport.set_mode(ViewportMode.PBR_3D)
        self.render_now()
        self.statusBar().showMessage(
            f"3D model yüklendi: {mesh.name} ({mesh.triangle_count:,} üçgen)", 4500
        )
        return mesh

    def _on_custom_mesh_requested(self, path: str) -> None:
        try:
            self.load_custom_mesh(path)
        except MeshLoadError as exc:
            QMessageBox.critical(self, "3D Model Yükleme Hatası", str(exc))

    def _on_seed_changed(self, layer_id: str, seed: int) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        if layer.seed == int(seed):
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"Seed: {layer.name}",
                layer_id=layer_id,
                prop_kind="seed",
                before_value=layer.seed,
                after_value=int(seed),
                mergeable=True,
            )
        )

    def _on_name_changed(self, layer_id: str, new_name: str) -> None:
        if self._applying_undo:
            return
        try:
            layer = self.document.stack.get_by_id(layer_id)
        except KeyError:
            return
        if layer.name == new_name:
            return
        self.undo_stack.push(
            LayerPropertyCommand(
                self,
                f"Yeniden Adlandır: {new_name}",
                layer_id=layer_id,
                prop_kind="name",
                before_value=layer.name,
                after_value=new_name,
                mergeable=False,
            )
        )

    def _on_reset_params(self, layer_id: str) -> None:
        if self._applying_undo:
            return
        before_stack = self.document.stack.to_dict()
        work = LayerStack.from_dict(before_stack)
        try:
            layer = work.get_by_id(layer_id)
        except KeyError:
            return
        changed = False
        if layer.layer_type == "custom_glsl" and layer.custom_uniforms:
            layer.clear_custom_uniforms()
            changed = True
        elif layer.set_params(layer.spec.default_params()):
            if layer.layer_type == "custom_glsl":
                layer.clear_custom_uniforms()
            changed = True
        if not changed:
            return
        self.undo_stack.push(
            DocumentSnapshotCommand(
                self,
                f"Parametreleri Sıfırla: {layer.name}",
                before_stack=before_stack,
                after_stack=work.to_dict(),
                before_selected_id=self._selected_layer_id,
                after_selected_id=layer_id,
            )
        )

    def _on_resolution_changed(self, width: int, height: int) -> None:
        if self._applying_undo:
            return
        if self.document.stack.resolution == (int(width), int(height)):
            return
        before_stack = self.document.stack.to_dict()
        work = LayerStack.from_dict(before_stack)
        work.set_resolution(width, height)
        self.undo_stack.push(
            DocumentSnapshotCommand(
                self,
                f"Çözünürlük: {width}×{height}",
                before_stack=before_stack,
                after_stack=work.to_dict(),
                before_selected_id=self._selected_layer_id,
                after_selected_id=self._selected_layer_id,
            )
        )

    # --- Project Save / Load & PNG Export ---

    def _confirm_discard_changes(self) -> bool:
        if not self._modified or self._skip_close_prompt:
            return True
        reply = QMessageBox.question(
            self,
            APP_TITLE,
            "Kaydedilmemiş değişiklikler var. Devam etmek istiyor musunuz?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            return False
        if reply == QMessageBox.StandardButton.Save:
            return self.action_save_project()
        return True

    def action_new_project(self) -> None:
        if not self._confirm_discard_changes():
            return
        self.undo_stack.clear()
        self.document = create_default_project()
        self.pbr_settings = PBRSettings.from_dict(self.document.metadata.get("pbr"))
        self._selected_layer_id = (
            self.document.stack.layers[-1].id if len(self.document.stack) > 0 else None
        )
        self._pbr_dirty = True
        self._mark_modified(False)
        self._sync_all_panels()
        self.render_now()
        self.viewport.fit_to_view()

    def save_project_to_path(self, path: str | Path) -> Path:
        """Persist current document and PBR settings to a non-destructive .json file."""
        target = Path(path)
        self.document.name = target.stem
        self.document.metadata["pbr"] = self.pbr_settings.to_dict()
        saved_path = save_project(self.document, target)
        self._mark_modified(False)
        self.statusBar().showMessage(f"Proje kaydedildi: {saved_path}", 4000)
        return saved_path

    def load_project_from_path(self, path: str | Path) -> ProjectDocument:
        """Load a non-destructive .json project file and refresh UI + GPU output."""
        doc = load_project(path)
        self.undo_stack.clear()
        self.document = doc
        self.pbr_settings = PBRSettings.from_dict(doc.metadata.get("pbr"))
        self._selected_layer_id = (
            doc.stack.layers[-1].id if len(doc.stack) > 0 else None
        )
        self._pbr_dirty = True
        self._mark_modified(False)
        self._sync_all_panels()
        self.render_now()
        self.viewport.fit_to_view()
        self.statusBar().showMessage(f"Proje yüklendi: {doc.file_path}", 4000)
        return doc

    def export_png_to_path(
        self,
        path: str | Path,
        channel: PBRChannel | None = None,
    ) -> Path:
        """Export active PBR channel (or composite) to an 8-bit RGBA PNG."""
        target_ch = (
            channel
            if channel is not None
            else (
                PBRChannel.COMPOSITE
                if self.viewport.mode == ViewportMode.PBR_3D
                else self.viewport.active_channel
            )
        )
        out_path = self.engine.save_channel_png(
            self.document.stack,
            self.pbr_settings,
            target_ch,
            path,
        )
        self.statusBar().showMessage(
            f"PNG dışa aktarıldı ({target_ch.label}): {out_path}", 4000
        )
        return out_path

    def action_open_project(self) -> None:
        if not self._confirm_discard_changes():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Proje Aç",
            "",
            "MKC's Material Lab Projesi (*.json);;Tüm Dosyalar (*)",
        )
        if not path:
            return
        try:
            self.load_project_from_path(path)
        except ProjectFileError as exc:
            QMessageBox.critical(self, "Proje Yükleme Hatası", str(exc))

    def action_save_project(self) -> bool:
        if self.document.file_path is not None:
            self.save_project_to_path(self.document.file_path)
            return True
        return self.action_save_project_as()

    def action_save_project_as(self) -> bool:
        suggested = f"{self.document.name}.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Projeyi Kaydet",
            suggested,
            "MKC's Material Lab Projesi (*.json)",
        )
        if not path:
            return False
        self.save_project_to_path(path)
        return True

    # --- Presets, Drag-and-Drop Palettes/SVG & Batch Seed ---

    def apply_preset(self, preset: MaterialPreset) -> None:
        """Load a built-in or user MaterialPreset into the active document."""
        self.undo_stack.clear()
        self.document = preset.to_document()
        self.pbr_settings = PBRSettings.from_dict(self.document.metadata.get("pbr"))
        self._selected_layer_id = (
            self.document.stack.layers[-1].id if len(self.document.stack) > 0 else None
        )
        self._pbr_dirty = True
        self._mark_modified(False)
        self._sync_all_panels()
        self.render_now()
        self.viewport.fit_to_view()
        self.statusBar().showMessage(f"Şablon yüklendi: {preset.name}", 4000)

    def save_current_as_preset(
        self,
        name: str,
        category: str = "Özel",
        *,
        user_dir: Path | None = None,
    ) -> MaterialPreset:
        """Save current non-destructive layer graph + PBR settings as a reusable user preset."""
        target_dir = user_dir or self.layer_panel.preset_panel.user_presets_dir
        preset = save_user_preset(
            name=name,
            category=category,
            stack=self.document.stack,
            pbr_settings=self.pbr_settings,
            user_dir=target_dir,
        )
        self.layer_panel.preset_panel.reload_presets(invalidate_cache=False)
        self.statusBar().showMessage(f"Şablon kaydedildi: {preset.name}", 4000)
        return preset

    def action_save_current_as_preset(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Şablon Kaydet",
            "Yeni şablon adı:",
            text=self.document.name,
        )
        if not ok or not name.strip():
            return
        self.save_current_as_preset(name.strip(), category="Özel")

    def _on_preset_deleted(self, preset: MaterialPreset) -> None:
        if delete_user_preset(preset):
            self.layer_panel.preset_panel.reload_presets(invalidate_cache=True)
            self.statusBar().showMessage(f"Şablon silindi: {preset.name}", 3500)

    def create_batch_dialog(self, default_dir: Path | None = None) -> BatchSeedDialog:
        base_dir = default_dir or (
            self.document.file_path.parent if self.document.file_path else Path.cwd()
        )
        return BatchSeedDialog(
            self.engine,
            self.document.stack,
            self.pbr_settings,
            base_name=self.document.name,
            default_dir=base_dir,
            parent=self,
        )

    def action_open_batch_dialog(self) -> None:
        dialog = self.create_batch_dialog()
        dialog.exec()
        if dialog.last_result is not None:
            res = dialog.last_result
            self.statusBar().showMessage(
                f"Batch Seed tamamlandı: {res.variation_count} varyasyon, "
                f"{len(res.files)} dosya ({res.elapsed_ms:.1f} ms)",
                5000,
            )

    def handle_dropped_file(self, path: str | Path) -> bool:
        """Handle a dropped local .hex/.gpl/.pal palette, .svg vector, .json project, or image."""
        src = Path(path)
        if not src.is_file():
            return False
        ext = src.suffix.lower()

        if ext in (".hex", ".gpl", ".pal"):
            try:
                pal = load_palette_file(src)
            except PaletteFileError as exc:
                QMessageBox.warning(self, "Palet Yükleme Hatası", str(exc))
                return False

            target = self._current_layer()
            if target is None or target.layer_type not in ("color_ramp", "pixel_art"):
                # Reuse topmost color_ramp or pixel_art if present; otherwise append Color Ramp
                existing = next(
                    (
                        l
                        for l in reversed(self.document.stack.layers)
                        if l.layer_type in ("color_ramp", "pixel_art")
                    ),
                    None,
                )
                if existing is not None:
                    target = existing
                else:
                    target = Layer("color_ramp", name=f"Color Ramp ({pal.name})")
                    self.document.stack.add_layer(target)

            if target.layer_type == "color_ramp":
                target.set_params(
                    {"palette_path": str(src), "palette_preset": len(BUILTIN_RAMPS)}
                )
            elif target.layer_type == "pixel_art":
                target.set_params({"palette_path": str(src), "palette_mode": 6})

            self._selected_layer_id = target.id
            self._mark_modified(True)
            self._sync_all_panels()
            self.render_now()
            self.statusBar().showMessage(
                f"Lospec paleti yüklendi ({len(pal.colors)} renk): {src.name}", 4500
            )
            return True

        if ext == ".svg":
            target = self._current_layer()
            if target is not None and target.layer_type == "svg_mask":
                target.set_param("svg_path", str(src))
            else:
                target = Layer(
                    "svg_mask",
                    name=f"SVG: {src.stem}",
                    blend_mode=BlendMode.NORMAL,
                    opacity=1.0,
                    params={"svg_path": str(src), "output_mode": 1},
                )
                self.document.stack.add_layer(target)
            self._selected_layer_id = target.id
            self._mark_modified(True)
            self._sync_all_panels()
            self.render_now()
            self.statusBar().showMessage(f"SVG maske yüklendi: {src.name}", 4500)
            return True

        if ext in (".png", ".jpg", ".jpeg", ".tga", ".tif", ".tiff", ".webp", ".bmp"):
            target = self._current_layer()
            if target is not None and target.layer_type == "image_input":
                target.set_param("image_path", str(src))
            else:
                target = Layer(
                    "image_input",
                    name=f"Image: {src.stem}",
                    blend_mode=BlendMode.NORMAL,
                    opacity=1.0,
                    params={"image_path": str(src)},
                )
                self.document.stack.add_layer(target)
            self._selected_layer_id = target.id
            self._mark_modified(True)
            self._sync_all_panels()
            self.render_now()
            self.statusBar().showMessage(f"Görsel katmanı yüklendi: {src.name}", 4500)
            return True

        if ext in (".obj", ".glb"):
            try:
                self.load_custom_mesh(src)
                return True
            except MeshLoadError as exc:
                QMessageBox.critical(self, "3D Model Yükleme Hatası", str(exc))
                return False

        if ext in (".frag", ".glsl"):
            target = self._current_layer()
            if target is not None and target.layer_type == "custom_glsl":
                target.set_param("shader_path", str(src))
                target.clear_custom_uniforms()
            else:
                target = Layer(
                    "custom_glsl",
                    name=f"GLSL: {src.stem}",
                    blend_mode=BlendMode.NORMAL,
                    opacity=1.0,
                    params={"shader_path": str(src)},
                )
                self.document.stack.add_layer(target)
            self._selected_layer_id = target.id
            status = self.engine.reload_custom_shader(target)
            self._mark_modified(True)
            self._sync_all_panels()
            self.render_now()
            self.statusBar().showMessage(
                f"Özel GLSL {'yüklendi' if status.ok else 'derleme hatası'}: {src.name}",
                4500,
            )
            return True

        if ext == ".json":
            try:
                self.load_project_from_path(src)
                return True
            except ProjectFileError as exc:
                QMessageBox.critical(self, "Proje Yükleme Hatası", str(exc))
                return False

        return False

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    ext = Path(url.toLocalFile()).suffix.lower()
                    if ext in (
                        ".hex",
                        ".gpl",
                        ".pal",
                        ".svg",
                        ".obj",
                        ".glb",
                        ".frag",
                        ".glsl",
                        ".json",
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".tga",
                        ".tif",
                        ".tiff",
                        ".webp",
                        ".bmp",
                    ):
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile() and self.handle_dropped_file(url.toLocalFile()):
                event.acceptProposedAction()
                return
        event.ignore()

    def create_export_dialog(self, default_dir: Path | None = None) -> ExportDialog:
        """Instantiate the Channel Packer & Multi-Format Export Dialog."""
        base_dir = default_dir or (
            self.document.file_path.parent if self.document.file_path else Path.cwd()
        )
        return ExportDialog(
            self.engine,
            self.document.stack,
            self.pbr_settings,
            base_name=self.document.name,
            default_dir=base_dir,
            parent=self,
        )

    def action_open_export_dialog(self) -> None:
        dialog = self.create_export_dialog()
        dialog.exec()
        if dialog.last_result is not None:
            res = dialog.last_result
            self.statusBar().showMessage(
                f"Dışa aktarıldı: {len(res.files)} dosya ({res.export_format.display_name}, "
                f"{res.resolution[0]}×{res.resolution[1]})",
                5000,
            )

    def action_export_png(self) -> None:
        ch = (
            PBRChannel.COMPOSITE
            if self.viewport.mode == ViewportMode.PBR_3D
            else self.viewport.active_channel
        )
        suffix = "" if ch == PBRChannel.COMPOSITE else f"_{ch.value}"
        suggested = f"{self.document.name}{suffix}.png"
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"PNG Olarak Dışa Aktar ({ch.label})",
            suggested,
            "PNG Görseli (*.png)",
        )
        if not path:
            return
        if not path.lower().endswith(".png"):
            path = f"{path}.png"
        self.export_png_to_path(path, channel=ch)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._confirm_discard_changes():
            event.ignore()
            return
        if not self._closed:
            self._closed = True
            if self._anim_timer.isActive():
                self._anim_timer.stop()
            if self._render_timer.isActive():
                self._render_timer.stop()
            self.preview3d.release()
            if self._owns_engine:
                self.engine.release()
        event.accept()
