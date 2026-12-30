"""Lightweight Bilingual EN / TR Internationalization for MKC's Material Lab.

The application always launches in English ("en") by default and supports
instant live switching between English ("en") and Turkish ("tr") with zero
restart. Kept strictly inside ui/ so core/ and exporters/ stay UI-independent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "tr")
DEFAULT_LANGUAGE: str = "en"
UI_STATE_PATH = Path.home() / ".config" / "mkc-material-lab" / "ui_state.json"

_current_language: str = DEFAULT_LANGUAGE


def get_language() -> str:
    """Return active UI language code ('en' or 'tr')."""
    return _current_language


def set_language(lang: str) -> str:
    """Set active UI language ('en' or 'tr') and return the normalized code."""
    global _current_language
    normalized = str(lang).strip().lower()
    if normalized not in SUPPORTED_LANGUAGES:
        normalized = DEFAULT_LANGUAGE
    _current_language = normalized
    return _current_language


def load_ui_state(state_path: Path | None = None) -> dict[str, Any]:
    """Read lightweight persistent UI flags (such as first-run tour completion)."""
    path = state_path or UI_STATE_PATH
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_ui_state(updates: dict[str, Any], state_path: Path | None = None) -> None:
    """Merge and persist lightweight UI flags."""
    path = state_path or UI_STATE_PATH
    state = load_ui_state(path)
    state.update(updates)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


_TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        # Header Ribbon
        "btn_new": "New",
        "btn_open": "Open (.json)",
        "btn_save": "Save",
        "btn_export": "Export...",
        "btn_guide": "? Guide",
        "tip_guide": "Open Interactive Walkthrough Guide (F1)",
        "tip_lang_en": "Switch interface language to English",
        "tip_lang_tr": "Arayüz dilini Türkçe yap",

        # Menus
        "menu_file": "File",
        "menu_new": "New Project",
        "menu_open": "Open Project (.json)...",
        "menu_save": "Save",
        "menu_save_as": "Save As...",
        "menu_export_dialog": "Export (Channel Packer & Formats)...",
        "menu_batch": "Batch Seed Variations...",
        "menu_flipbook": "Flipbook / Sprite Sheet Export...",
        "menu_quick_png": "Quick Save PNG...",
        "menu_quit": "Quit",
        "menu_edit": "Edit",
        "menu_undo": "Undo",
        "menu_redo": "Redo",
        "menu_layer": "Layer",
        "menu_add_gen": "Add Generator",
        "menu_add_filter": "Add Filter",
        "menu_dup_layer": "Duplicate Selected Layer",
        "menu_del_layer": "Delete Selected Layer",
        "menu_view": "View",
        "menu_2d_single": "2D Single",
        "menu_2d_tiling": "2D 3×3 Tiling",
        "menu_3d_pbr": "3D PBR Preview",
        "menu_seam_guides": "Toggle Seam Guides",
        "menu_fit_view": "Fit / Reset View",
        "menu_help": "Help",
        "menu_start_guide": "Start Interactive Guide (How to Build Materials)",
        "menu_language": "Language",

        # Status Bar & Dialog Prompts
        "status_ready": "Ready",
        "status_cache_fmt": "{hit} · Gen: {gen} | Blend: {blend} | Skipped: {skip} | {ms:.1f} ms",
        "confirm_discard": "You have unsaved changes. How would you like to proceed?",
        "msg_saved": "Project saved: {path}",
        "msg_loaded": "Project loaded: {path}",
        "msg_png_exported": "PNG exported ({channel}): {path}",
        "msg_preset_loaded": "Preset loaded: {name}",
        "msg_preset_saved": "Preset saved: {name}",
        "msg_preset_deleted": "Preset deleted: {name}",
        "msg_mesh_loaded": "3D model loaded: {name} ({tris:,} triangles)",
        "msg_glsl_status": "GLSL {state}: {name}",
        "msg_glsl_ok": "compiled",
        "msg_glsl_err": "compile error",
        "msg_palette_loaded": "Lospec palette loaded ({count} colors): {name}",
        "msg_svg_loaded": "SVG mask loaded: {name}",
        "msg_image_loaded": "Image layer loaded: {name}",
        "msg_batch_done": "Batch Seed complete: {count} variations, {files} files ({ms:.1f} ms)",
        "msg_flipbook_done": "Flipbook exported: {frames} frames, {files} files ({ms:.1f} ms)",
        "msg_export_done": "Exported: {files} files ({fmt}, {w}×{h})",
        "dlg_open_project": "Open Project",
        "dlg_save_project": "Save Project",
        "dlg_save_preset_title": "Save Preset",
        "dlg_save_preset_prompt": "New preset name:",
        "dlg_export_png": "Export PNG ({channel})",
        "err_project_load": "Project Load Error",
        "err_mesh_load": "3D Model Load Error",
        "err_palette_load": "Palette Load Error",
        "filter_project": "MKC's Material Lab Project (*.json);;All Files (*)",
        "filter_png": "PNG Image (*.png)",

        # Left Panel — Layer Stack & Presets
        "panel_layers": "LAYER STACK",
        "panel_presets": "PRESET LIBRARY",
        "tab_layers": "Layers",
        "tab_presets": "Presets",
        "prefix_gen": "[Gen]",
        "prefix_filter": "[Filter]",
        "btn_add_layer": "+ Add",
        "btn_dup": "Duplicate",
        "btn_del": "Delete",
        "tip_vis": "Show / Hide Layer",
        "tip_up": "Move Layer Up",
        "tip_down": "Move Layer Down",
        "tip_dup": "Duplicate Selected Layer (Ctrl+D)",
        "tip_del": "Delete Selected Layer (Del)",
        "sec_compositing": "COMPOSITING",
        "lbl_blend": "Blend",
        "lbl_opacity": "Opacity",
        "lbl_height_contrast": "Height Contrast",
        "btn_save_preset": "+ Save Current Graph as Preset",
        "empty_presets": "No presets in this category yet.",
        "tip_del_preset": "Delete user preset",
        "cat_all": "All",
        "cat_3d": "3D PBR",
        "cat_pixel": "Pixel Art",
        "cat_poster": "Poster / 2D",
        "cat_custom": "Custom",

        # Center Viewport (2D / 3x3 / 3D / Playback)
        "mode_2d_single": "2D Single",
        "mode_2d_tiling": "2D 3×3 Tiling",
        "mode_3d_pbr": "3D PBR",
        "btn_seam": "Seam",
        "btn_nn": "NN",
        "btn_fit": "Fit",
        "lbl_channel": "CHANNEL:",
        "tip_single": "Single 2D preview (1)",
        "tip_tiling": "3×3 seamless tiling preview (2)",
        "tip_3d": "3D PBR Sphere/Cube/Custom preview (3)",
        "tip_seam": "Toggle 3×3 tile seam guidelines (G)",
        "tip_nn": "Nearest-Neighbor crisp pixels (auto on <=128px Pixel Art)",
        "tip_fit": "Fit to view (F / Double Click)",
        "tip_1to1": "Actual Pixel Size (100%)",
        "canvas_empty": "EMPTY CANVAS — ADD A LAYER ON THE LEFT PANEL",
        "btn_play": "▶ Play",
        "btn_pause": "❚❚ Pause",
        "tip_play": "Play / Pause seamless u_time loop animation",
        "btn_flipbook": "Flipbook...",
        "tip_flipbook": "Export Sprite Sheet (4×4, 8×8) or Image Sequence (Ctrl+Shift+F)",

        # 3D Viewport Bar & HUD
        "lbl_model": "Model:",
        "btn_sphere": "Sphere",
        "btn_cube": "Cube",
        "btn_custom_mesh": "Custom",
        "tip_custom_mesh": "Loaded custom .OBJ / .GLB model",
        "tip_load_mesh": "Load custom .OBJ or .GLB 3D model (or drag & drop)",
        "lbl_light_angle": "Light Angle",
        "tip_light_slider": "Rotate key light azimuth (or right-drag in 3D view)",
        "btn_reset": "Reset",
        "tip_reset_3d": "Reset camera & light angle to defaults",
        "hud_3d": "3D PBR · {mesh}  |  Light: {az}° / {el}°  |  Left: Orbit · Right: Light · Drop: .OBJ/.GLB",
        "mesh_sphere": "SPHERE",
        "mesh_cube": "CUBE",
        "dlg_pick_mesh": "Select Custom 3D Model (.OBJ / .GLB)",

        # Right Panel — Inspector & PBR Derivation
        "panel_inspector": "INSPECTOR",
        "tab_layer": "Layer",
        "tab_pbr": "PBR Derivation",
        "empty_inspector": "Select a layer in the left panel\nto edit its parameters.",
        "sec_layer_name": "LAYER NAME",
        "lbl_seed": "Seed",
        "btn_random": "Random",
        "tip_random": "Generate a new random Seed",
        "sec_params": "PARAMETERS",
        "tip_reset_params": "Reset layer parameters to defaults",
        "sec_glsl": "GLSL SHADER",
        "glsl_ok": "OK",
        "glsl_err": "ERROR",
        "glsl_idle": "IDLE",
        "btn_compile": "Compile",
        "tip_compile": "Recompile external .frag shader from disk",
        "glsl_no_uniforms": "No custom uniforms detected (float/int/bool/vec3 supported).",
        "sec_compile_log": "COMPILE LOG",
        "glsl_not_compiled": "Not compiled yet.",
        "sec_export": "OUTPUT & EXPORT",
        "lbl_resolution": "Resolution",
        "lbl_formats": "Formats",
        "btn_export_packer": "Export (Channel Packer)...",
        "btn_batch_seed": "Batch Seed...",
        "tip_batch_seed": "Generate N Seed variations from this graph (Ctrl+B)",
        "btn_quick_png": "Quick PNG...",
        "btn_quick_png_ch": "Quick PNG ({channel})...",
        "ph_palette": "Select or drop .hex / .gpl / .pal...",
        "ph_svg": "Select or drop .svg vector file...",
        "ph_shader": "Select or drop .frag GLSL shader...",
        "ph_file": "Select local file...",
        "btn_browse": "Browse...",

        # PBR Derivation Editor
        "pbr_sec_normal": "NORMAL MAP (SOBEL / SCHARR)",
        "pbr_normal_strength": "Normal Strength",
        "pbr_operator": "Operator",
        "pbr_sobel": "Sobel (3×3)",
        "pbr_scharr": "Scharr (High Isotropy)",
        "pbr_flip_y": "DirectX (-Y Invert Green Channel)",
        "pbr_sec_rm": "ROUGHNESS & METALLIC",
        "pbr_rough_base": "Base Roughness",
        "pbr_rough_contrast": "Roughness Contrast",
        "pbr_rough_min": "Min Roughness",
        "pbr_rough_max": "Max Roughness",
        "pbr_rough_invert": "Invert Height (Crevices Matte)",
        "pbr_metallic": "Metallic",
        "pbr_sec_ao": "AMBIENT OCCLUSION (AO)",
        "pbr_ao_radius": "AO Radius (px)",
        "pbr_ao_strength": "AO Strength",
        "pbr_ao_bias": "AO Bias",
        "pbr_sec_albedo": "ALBEDO TINTING",
        "pbr_tint_strength": "Height Tint Strength",
        "pbr_dark_tone": "Dark Tone",
        "pbr_light_tone": "Light Tone",

        # Export / Batch / Flipbook Dialogs
        "dlg_export_title": "MKC's Material Lab — Export & Channel Packer",
        "dlg_export_hdr": "EXPORT & CHANNEL PACKER",
        "badge_canvas": "ACTIVE CANVAS: {w}×{h}",
        "lbl_dest_dir": "Output Folder",
        "btn_choose_dir": "Choose Folder...",
        "lbl_base_name": "Base Name",
        "lbl_pack_preset": "Pack Preset",
        "lbl_format": "Format",
        "lbl_normal_dir": "Normal Convention",
        "norm_default": "Preset / Project Default",
        "norm_opengl": "OpenGL (+Y Green Up)",
        "norm_directx": "DirectX (-Y Green Inverted)",
        "sec_map_pack": "MAPS & CHANNEL MAPPING",
        "lbl_suffix": "File Suffix",
        "ch_r": "R Channel",
        "ch_g": "G Channel",
        "ch_b": "B Channel",
        "ch_a": "A Channel",
        "chk_invert": "Invert (1 - x)",
        "chk_alpha": "Include Alpha (A) Channel (RGBA)",
        "btn_cancel": "Cancel",
        "btn_close": "Close",
        "btn_do_export": "Export",
        "export_ready": "Ready — maps will be exported in the background.",
        "export_starting": "Starting background GPU worker...",
        "export_cancelling": "Cancelling — waiting for current step...",
        "export_done": "Done ({ms:.1f} ms · {n} files · {kb:.1f} KB): {names}",
        "export_err_title": "Export Error",
        "res_project": "Project ({w}×{h})",
        "dlg_batch_title": "MKC's Material Lab — Batch Seed Variations",
        "dlg_batch_hdr": "BATCH SEED VARIATIONS",
        "lbl_var_count": "Variations",
        "lbl_start_seed": "Start Offset",
        "lbl_seed_step": "Seed Step",
        "chk_subfolder": "Create subfolder per variation (v01_s0/...)",
        "batch_ready": "Ready — generates N unique Seed variations of the current graph.",
        "batch_preview": "Preview ({total} files): {first}  ···  {last}",
        "btn_run_batch": "Generate Variations",
        "batch_done": "Done: {count} variations, {files} files ({ms:.1f} ms) → {out}",
        "batch_err_title": "Batch Seed Error",
        "dlg_flipbook_title": "MKC's Material Lab — Flipbook / Sprite Sheet Export",
        "dlg_flipbook_hdr": "ANIMATION / FLIPBOOK (SPRITE SHEET)",
        "lbl_out_mode": "Output Mode",
        "lbl_grid_preset": "Grid Preset",
        "lbl_cols": "Columns",
        "lbl_rows": "Rows",
        "lbl_frame_size": "Frame Size",
        "lbl_channel_single": "Channel",
        "fb_ready": "Ready — renders seamless u_time ∈ [0, 1) loop frames.",
        "btn_run_flipbook": "Export Flipbook",
        "fb_done": "Done ({ms:.1f} ms): {frames} frames, {files} files ({w}×{h})",
        "fb_err_title": "Flipbook Error",
        "fb_mode_sheet": "Sprite Sheet Atlas (Grid)",
        "fb_mode_seq": "Image Sequence (Numbered Frames)",
        "fb_custom_grid": "Custom Grid",
        "fb_frames_unit": "frames",
        "fb_per_frame": "/ frame",

        # Guided Onboarding Tour (Driver.js-style 8-Step Walkthrough)
        "tour_step_badge": "STEP {cur} / {total}",
        "tour_skip": "Skip Tour",
        "tour_back": "← Back",
        "tour_next": "Next →",
        "tour_finish": "Start Creating ✓",
        "tour_s1_title": "Welcome to MKC's Material Lab",
        "tour_s1_body": (
            "Create 100% procedural, AI-free 3D PBR materials, Pixel Art tiles, and graphic overlays "
            "using GPU-accelerated 32-bit float layers.\n\n"
            "Every material is built like a stack from bottom to top — just like Photoshop or Substance, "
            "with instant Normal, Roughness, AO, and 3D preview."
        ),
        "tour_s1_tip": "How to build from scratch:  1. Base Generator  →  2. Detail Layer + Blend  →  3. Filters (Warp/Color)  →  4. 3D PBR & Export",
        "tour_s2_title": "1. Start From Scratch in the Layer Stack",
        "tour_s2_body": (
            "Your material is evaluated from bottom to top. Start with a base [Gen] layer "
            "(such as Perlin / fBM, Voronoi, or Brick / Grid / Hex), then stack a second layer on top.\n\n"
            "Use Compositing at the bottom (Blend: Multiply, Overlay, or Height Blend + Opacity) "
            "to combine shapes and drag layers to reorder them."
        ),
        "tour_s2_tip": "Tip: Try stacking Brick / Grid / Hex + Voronoi (Multiply) for weathered stone walls!",
        "tour_s3_title": "2. Shape & Color With Filters + Drag & Drop",
        "tour_s3_body": (
            "Add [Filter] layers above your generators to transform the result:\n"
            "• Warp / Distort — organic stone, wood grain, marble\n"
            "• Levels / Contrast — sharpen height & contrast\n"
            "• Color Ramp — colorize height with Lospec palettes\n"
            "• Pixel Art / Halftone / Alpha Overlay — stylized 2D output"
        ),
        "tour_s3_tip": "Drag & Drop anywhere: .png/.jpg photos (De-Lighting), .svg badges, .hex/.gpl/.pal palettes, or custom .frag GLSL shaders!",
        "tour_s4_title": "3. Dial In Parameters Live (With Undo/Redo)",
        "tour_s4_body": (
            "Clicking any layer automatically builds its live parameter sliders here. "
            "Every drag updates the 32-bit GPU canvas in milliseconds while caching unchanged lower layers.\n\n"
            "Experiment freely — press Ctrl+Z / Ctrl+Shift+Z anytime to Undo or Redo."
        ),
        "tour_s4_tip": "Click 'Random' on Seed to roll infinite unique variations without losing your structure.",
        "tour_s5_title": "4. Check Seams in 3×3 Tiling & Inspect in 3D PBR",
        "tour_s5_body": (
            "Use the top viewport bar (or keys 1, 2, 3) to switch instantly:\n"
            "• 2D Single (1) — inspect exact pixels & RGBA32F values under cursor\n"
            "• 2D 3×3 Tiling (2) — verify zero seams (press G for tile guides)\n"
            "• 3D PBR (3) — orbit with left-drag, rotate light with right-drag, or drop .OBJ / .GLB models!"
        ),
        "tour_s5_tip": "Use the CHANNEL bar below the toolbar to inspect Height, Albedo, Normal, Roughness, AO, and Metallic.",
        "tour_s6_title": "5. Automatic PBR Maps From Your Layers",
        "tour_s6_body": (
            "You don't have to paint Normal, Roughness, or AO maps separately! "
            "Switch to the 'PBR Derivation' tab to tune Sobel/Scharr Normal strength, "
            "OpenGL/DirectX green direction, Roughness range, Metallic, AO crevices, and Albedo tinting live."
        ),
        "tour_s6_tip": "Open 3D PBR view (key 3) while adjusting Normal Strength & Roughness to see instant lighting response.",
        "tour_s7_title": "6. Learn Fast With Ready-Made Presets",
        "tour_s7_body": (
            "Not sure where to start? Open the 'Presets' tab and click any built-in template "
            "(Rusted Metal, 64×64 Pixel Grass, Worn Poster Paper, Fractured Basalt).\n\n"
            "Inspect its layer stack to see how it's built, tweak it, or save your own graph as a reusable preset!"
        ),
        "tour_s7_tip": "Presets are 100% non-destructive .json recipes — zero baked pixels.",
        "tour_s8_title": "7. Export PBR Packs, Batch Seeds & Flipbooks",
        "tour_s8_body": (
            "Ready for Unreal, Unity, Blender, Godot, or graphic design?\n"
            "• Export (Ctrl+E) — Unreal ORM, Unity MetallicSmoothness/HDRP, Custom R/G/B/A in 8/16-bit PNG, TGA & TIFF up to 4K\n"
            "• Batch Seed (Ctrl+B) — export 10–200 unique seed variations at once\n"
            "• Flipbook (Ctrl+Shift+F) — animate u_time loops & export Sprite Sheets"
        ),
        "tour_s8_tip": "All exports run in the background without freezing the app. Press F1 or click '? Guide' anytime to replay this tour!",
    },
    "tr": {
        # Header Ribbon
        "btn_new": "Yeni",
        "btn_open": "Aç (.json)",
        "btn_save": "Kaydet",
        "btn_export": "Dışa Aktar...",
        "btn_guide": "? Rehber",
        "tip_guide": "Etkileşimli Başlangıç Rehberini Aç (F1)",
        "tip_lang_en": "Switch interface language to English",
        "tip_lang_tr": "Arayüz dilini Türkçe yap",

        # Menus
        "menu_file": "Dosya",
        "menu_new": "Yeni Proje",
        "menu_open": "Proje Aç (.json)...",
        "menu_save": "Kaydet",
        "menu_save_as": "Farklı Kaydet...",
        "menu_export_dialog": "Dışa Aktar (Channel Packer & Formatlar)...",
        "menu_batch": "Toplu Varyasyon (Batch Seed)...",
        "menu_flipbook": "Flipbook / Sprite Sheet Dışa Aktar...",
        "menu_quick_png": "Hızlı PNG Kaydet...",
        "menu_quit": "Çıkış",
        "menu_edit": "Düzenle",
        "menu_undo": "Geri Al",
        "menu_redo": "İleri Al",
        "menu_layer": "Katman",
        "menu_add_gen": "Üreteç Ekle",
        "menu_add_filter": "Filtre Ekle",
        "menu_dup_layer": "Seçili Katmanı Çoğalt",
        "menu_del_layer": "Seçili Katmanı Sil",
        "menu_view": "Görünüm",
        "menu_2d_single": "2D Tekli",
        "menu_2d_tiling": "2D 3×3 Tiling",
        "menu_3d_pbr": "3D PBR Önizleme",
        "menu_seam_guides": "Dikiş Çizgilerini Aç/Kapat",
        "menu_fit_view": "Görünümü Sığdır / Sıfırla",
        "menu_help": "Yardım",
        "menu_start_guide": "Etkileşimli Rehberi Başlat (Sıfırdan Materyal)",
        "menu_language": "Dil / Language",

        # Status Bar & Dialog Prompts
        "status_ready": "Hazır",
        "status_cache_fmt": "{hit} · Gen: {gen} | Blend: {blend} | Atlanan: {skip} | {ms:.1f} ms",
        "confirm_discard": "Kaydedilmemiş değişiklikler var. Devam etmek istiyor musunuz?",
        "msg_saved": "Proje kaydedildi: {path}",
        "msg_loaded": "Proje yüklendi: {path}",
        "msg_png_exported": "PNG dışa aktarıldı ({channel}): {path}",
        "msg_preset_loaded": "Şablon yüklendi: {name}",
        "msg_preset_saved": "Şablon kaydedildi: {name}",
        "msg_preset_deleted": "Şablon silindi: {name}",
        "msg_mesh_loaded": "3D model yüklendi: {name} ({tris:,} üçgen)",
        "msg_glsl_status": "GLSL {state}: {name}",
        "msg_glsl_ok": "derlendi",
        "msg_glsl_err": "derleme hatası",
        "msg_palette_loaded": "Lospec paleti yüklendi ({count} renk): {name}",
        "msg_svg_loaded": "SVG maske yüklendi: {name}",
        "msg_image_loaded": "Görsel katmanı yüklendi: {name}",
        "msg_batch_done": "Batch Seed tamamlandı: {count} varyasyon, {files} dosya ({ms:.1f} ms)",
        "msg_flipbook_done": "Flipbook dışa aktarıldı: {frames} kare, {files} dosya ({ms:.1f} ms)",
        "msg_export_done": "Dışa aktarıldı: {files} dosya ({fmt}, {w}×{h})",
        "dlg_open_project": "Proje Aç",
        "dlg_save_project": "Projeyi Kaydet",
        "dlg_save_preset_title": "Şablon Kaydet",
        "dlg_save_preset_prompt": "Yeni şablon adı:",
        "dlg_export_png": "PNG Olarak Dışa Aktar ({channel})",
        "err_project_load": "Proje Yükleme Hatası",
        "err_mesh_load": "3D Model Yükleme Hatası",
        "err_palette_load": "Palet Yükleme Hatası",
        "filter_project": "MKC's Material Lab Projesi (*.json);;Tüm Dosyalar (*)",
        "filter_png": "PNG Görseli (*.png)",

        # Left Panel — Layer Stack & Presets
        "panel_layers": "KATMAN YIĞINI",
        "panel_presets": "ŞABLON KÜTÜPHANESİ",
        "tab_layers": "Katmanlar",
        "tab_presets": "Şablonlar",
        "prefix_gen": "[Üreteç]",
        "prefix_filter": "[Filtre]",
        "btn_add_layer": "+ Ekle",
        "btn_dup": "Çoğalt",
        "btn_del": "Sil",
        "tip_vis": "Katmanı Göster / Gizle",
        "tip_up": "Katmanı Yukarı Taşı",
        "tip_down": "Katmanı Aşağı Taşı",
        "tip_dup": "Seçili Katmanı Çoğalt (Ctrl+D)",
        "tip_del": "Seçili Katmanı Sil (Del)",
        "sec_compositing": "KARIŞTIRMA (COMPOSITING)",
        "lbl_blend": "Blend",
        "lbl_opacity": "Opaklık",
        "lbl_height_contrast": "Yükseklik Kontrastı",
        "btn_save_preset": "+ Mevcut Grafiği Şablon Kaydet",
        "empty_presets": "Bu kategoride henüz şablon yok.",
        "tip_del_preset": "Kullanıcı şablonunu sil",
        "cat_all": "Tümü",
        "cat_3d": "3D PBR",
        "cat_pixel": "Pixel Art",
        "cat_poster": "Afiş / 2D",
        "cat_custom": "Özel",

        # Center Viewport (2D / 3x3 / 3D / Playback)
        "mode_2d_single": "2D Tekli",
        "mode_2d_tiling": "2D 3×3 Tiling",
        "mode_3d_pbr": "3D PBR",
        "btn_seam": "Dikiş",
        "btn_nn": "NN",
        "btn_fit": "Sığdır",
        "lbl_channel": "KANAL:",
        "tip_single": "Tekli 2D önizleme (1)",
        "tip_tiling": "3×3 dikiş kontrolü önizlemesi (2)",
        "tip_3d": "3D PBR Küre/Küp/Özel model önizlemesi (3)",
        "tip_seam": "3×3 Tiling modunda karo birleşim (dikiş) çizgilerini göster (G)",
        "tip_nn": "Nearest-Neighbor piksel keskinliği (<=128px Pixel Art'ta otomatik)",
        "tip_fit": "Görünümü Sığdır (F / Çift Tık)",
        "tip_1to1": "Gerçek Piksel Boyutu (%100)",
        "canvas_empty": "BOŞ TUVAL — SOL PANELDE KATMAN EKLEYİN",
        "btn_play": "▶ Oynat",
        "btn_pause": "❚❚ Duraklat",
        "tip_play": "u_time döngü animasyonunu oynat / duraklat",
        "btn_flipbook": "Flipbook...",
        "tip_flipbook": "Sprite Sheet (4×4, 8×8) veya Sıralı Kare dışa aktar (Ctrl+Shift+F)",

        # 3D Viewport Bar & HUD
        "lbl_model": "Model:",
        "btn_sphere": "Küre",
        "btn_cube": "Küp",
        "btn_custom_mesh": "Özel",
        "tip_custom_mesh": "Yüklenen özel .OBJ / .GLB modeli",
        "tip_load_mesh": "Özel .OBJ veya .GLB 3D model yükle (veya sürükleyip bırak)",
        "lbl_light_angle": "Işık Açısı",
        "tip_light_slider": "Ana ışık açısını döndür (veya 3D sahnede sağ tık sürükle)",
        "btn_reset": "Sıfırla",
        "tip_reset_3d": "Kamera ve ışık açısını varsayılana sıfırla",
        "hud_3d": "3D PBR · {mesh}  |  Işık: {az}° / {el}°  |  Sol: Döndür · Sağ: Işık · Sürükle: .OBJ/.GLB",
        "mesh_sphere": "KÜRE",
        "mesh_cube": "KÜP",
        "dlg_pick_mesh": "Özel 3D Model Seç (.OBJ / .GLB)",

        # Right Panel — Inspector & PBR Derivation
        "panel_inspector": "ÖZELLİK DENETÇİSİ",
        "tab_layer": "Katman",
        "tab_pbr": "PBR Türetme",
        "empty_inspector": "Özelliklerini düzenlemek için\nsol panelden bir katman seçin.",
        "sec_layer_name": "KATMAN ADI",
        "lbl_seed": "Seed",
        "btn_random": "Rastgele",
        "tip_random": "Yeni rastgele Seed üret",
        "sec_params": "PARAMETRELER",
        "tip_reset_params": "Katman parametrelerini varsayılana sıfırla",
        "sec_glsl": "GLSL SHADER",
        "glsl_ok": "BAŞARILI",
        "glsl_err": "HATA",
        "glsl_idle": "BEKLİYOR",
        "btn_compile": "Derle",
        "tip_compile": "Harici .frag shader dosyasını diskten yeniden derle",
        "glsl_no_uniforms": "Algılanan özel uniform yok (float/int/bool/vec3 desteklenir).",
        "sec_compile_log": "DERLEME LOGU",
        "glsl_not_compiled": "Henüz derlenmedi.",
        "sec_export": "ÇIKTI VE DIŞA AKTARMA",
        "lbl_resolution": "Çözünürlük",
        "lbl_formats": "Formatlar",
        "btn_export_packer": "Dışa Aktar (Channel Packer)...",
        "btn_batch_seed": "Batch Seed...",
        "tip_batch_seed": "Aynı grafikten N adet Seed varyasyonu üret (Ctrl+B)",
        "btn_quick_png": "Hızlı PNG Kaydet...",
        "btn_quick_png_ch": "Hızlı PNG ({channel})...",
        "ph_palette": ".hex / .gpl / .pal seçin veya sürükleyin...",
        "ph_svg": ".svg dosyası seçin veya sürükleyin...",
        "ph_shader": ".frag GLSL shader seçin veya sürükleyin...",
        "ph_file": "Yerel dosya seçin...",
        "btn_browse": "Seç...",

        # PBR Derivation Editor
        "pbr_sec_normal": "NORMAL HARİTASI (SOBEL / SCHARR)",
        "pbr_normal_strength": "Normal Gücü",
        "pbr_operator": "Operatör",
        "pbr_sobel": "Sobel (3×3)",
        "pbr_scharr": "Scharr (Yüksek İzotropi)",
        "pbr_flip_y": "DirectX (-Y Yeşil Kanal Ters)",
        "pbr_sec_rm": "ROUGHNESS & METALLIC",
        "pbr_rough_base": "Baz Roughness",
        "pbr_rough_contrast": "Roughness Kontrast",
        "pbr_rough_min": "Min Roughness",
        "pbr_rough_max": "Max Roughness",
        "pbr_rough_invert": "Yüksekliği Ters Çevir (Çukurlar Mat)",
        "pbr_metallic": "Metallic",
        "pbr_sec_ao": "AMBIENT OCCLUSION (AO)",
        "pbr_ao_radius": "AO Yarıçapı (px)",
        "pbr_ao_strength": "AO Gücü",
        "pbr_ao_bias": "AO Eşiği (Bias)",
        "pbr_sec_albedo": "ALBEDO RENKLENDİRME",
        "pbr_tint_strength": "Height Ton Gücü",
        "pbr_dark_tone": "Koyu Ton",
        "pbr_light_tone": "Açık Ton",

        # Export / Batch / Flipbook Dialogs
        "dlg_export_title": "MKC's Material Lab — Dışa Aktarma & Kanal Paketleyici",
        "dlg_export_hdr": "DIŞA AKTARMA & KANAL PAKETLEYİCİ",
        "badge_canvas": "AKTİF TUVAL: {w}×{h}",
        "lbl_dest_dir": "Hedef Klasör",
        "btn_choose_dir": "Klasör Seç...",
        "lbl_base_name": "Temel Ad",
        "lbl_pack_preset": "Paket Şablonu",
        "lbl_format": "Format",
        "lbl_normal_dir": "Normal Yönü",
        "norm_default": "Şablon / Proje Varsayılanı",
        "norm_opengl": "OpenGL (+Y Yeşil Yukarı)",
        "norm_directx": "DirectX (-Y Yeşil Ters)",
        "sec_map_pack": "HARİTA VE KANAL EŞLEME",
        "lbl_suffix": "Dosya Eki",
        "ch_r": "R Kanalı",
        "ch_g": "G Kanalı",
        "ch_b": "B Kanalı",
        "ch_a": "A Kanalı",
        "chk_invert": "Ters (1 - x)",
        "chk_alpha": "Alpha (A) Kanalını Dahil Et (RGBA)",
        "btn_cancel": "İptal",
        "btn_close": "Kapat",
        "btn_do_export": "Dışa Aktar",
        "export_ready": "Hazır — seçili şablona göre arka planda dışa aktarılacak.",
        "export_starting": "Arka plan GPU işçisi başlatılıyor...",
        "export_cancelling": "İptal ediliyor — mevcut adımın bitmesi bekleniyor...",
        "export_done": "Tamamlandı ({ms:.1f} ms · {n} dosya · {kb:.1f} KB): {names}",
        "export_err_title": "Dışa Aktarma Hatası",
        "res_project": "Proje ({w}×{h})",
        "dlg_batch_title": "MKC's Material Lab — Toplu Varyasyon (Batch Seed)",
        "dlg_batch_hdr": "TOPLU VARYASYON (BATCH SEED)",
        "lbl_var_count": "Varyasyon Sayısı",
        "lbl_start_seed": "Başlangıç Ofseti",
        "lbl_seed_step": "Seed Adımı",
        "chk_subfolder": "Her varyasyon için ayrı alt klasör oluştur (v01_s0/...)",
        "batch_ready": "Hazır — mevcut katman grafiğinin N farklı Seed varyasyonu üretilecek.",
        "batch_preview": "Önizleme ({total} dosya): {first}  ···  {last}",
        "btn_run_batch": "Varyasyonları Üret",
        "batch_done": "Tamamlandı: {count} varyasyon, {files} dosya ({ms:.1f} ms) → {out}",
        "batch_err_title": "Toplu Varyasyon Hatası",
        "dlg_flipbook_title": "MKC's Material Lab — Flipbook / Sprite Sheet Dışa Aktarım",
        "dlg_flipbook_hdr": "ANİMASYON / FLİPBOOK (SPRİTE SHEET)",
        "lbl_out_mode": "Çıktı Modu",
        "lbl_grid_preset": "Izgara Şablonu",
        "lbl_cols": "Sütun (Cols)",
        "lbl_rows": "Satır (Rows)",
        "lbl_frame_size": "Kare Boyutu",
        "lbl_channel_single": "Kanal",
        "fb_ready": "Hazır — u_time ∈ [0, 1) kusursuz döngü kareleri üretilecek.",
        "btn_run_flipbook": "Flipbook Dışa Aktar",
        "fb_done": "Tamamlandı ({ms:.1f} ms): {frames} kare, {files} dosya ({w}×{h})",
        "fb_err_title": "Flipbook Hatası",
        "fb_mode_sheet": "Sprite Sheet Atlası (Izgara)",
        "fb_mode_seq": "Sıralı Kareler (Image Sequence)",
        "fb_custom_grid": "Özel Izgara",
        "fb_frames_unit": "kare",
        "fb_per_frame": "/ kare",

        # Guided Onboarding Tour (Driver.js-style 8-Step Walkthrough)
        "tour_step_badge": "ADIM {cur} / {total}",
        "tour_skip": "Turu Atla",
        "tour_back": "← Geri",
        "tour_next": "İleri →",
        "tour_finish": "Üretime Başla ✓",
        "tour_s1_title": "MKC's Material Lab'a Hoş Geldin",
        "tour_s1_body": (
            "Tamamen yerel ve yapay zekasız GPU katmanlarıyla 3D PBR materyaller, "
            "Pixel Art dokular ve grafik kaplamaları oluştur.\n\n"
            "Her materyal alttan üste doğru bir katman yığını olarak kurulur; "
            "Normal, Roughness, AO haritaları ve 3D önizleme anında otomatik türetilir."
        ),
        "tour_s1_tip": "Sıfırdan materyal tarifi:  1. Taban Üreteç  →  2. Detay Katmanı + Blend  →  3. Filtreler (Warp/Renk)  →  4. 3D PBR & Dışa Aktar",
        "tour_s2_title": "1. Sıfırdan Materyal: Katman Yığını",
        "tour_s2_body": (
            "Materyal alttan üste doğru hesaplanır. Önce bir [Üreteç] taban katmanı ekle "
            "(Perlin / fBM, Voronoi veya Brick / Grid / Hex), ardından üstüne ikinci bir katman koy.\n\n"
            "Alttaki Karıştırma (Blend: Multiply, Overlay veya Height Blend + Opaklık) kutusuyla "
            "katmanları harmanla; sürükle-bırak ile sırayı değiştir."
        ),
        "tour_s2_tip": "İpucu: Aşınmış taş duvar için Brick / Grid / Hex + Voronoi (Multiply) kombinasyonunu dene!",
        "tour_s3_title": "2. Filtreler & Sürükle-Bırak ile Şekillendir",
        "tour_s3_body": (
            "Üreteçlerin üstüne [Filtre] katmanları ekleyerek dokunu dönüştür:\n"
            "• Warp / Distort — organik taş, ahşap damarı, mermer kıvrımı\n"
            "• Levels / Contrast — yükseklik ve kontrast ayarı\n"
            "• Color Ramp — Lospec paletleriyle renklendirme\n"
            "• Pixel Art / Halftone / Alpha Overlay — stilize 2D çıktılar"
        ),
        "tour_s3_tip": "Pencereye sürükle-bırak: .png/.jpg (De-Lighting), .svg rozetler, .hex/.gpl/.pal paletler veya .frag GLSL shader'lar!",
        "tour_s4_title": "3. Parametreleri Canlı Ayarla (Geri Al / İleri Al)",
        "tour_s4_body": (
            "Soldan seçtiğin katmanın tüm parametre slider'ları burada otomatik oluşur. "
            "Her dokunuş 32-bit GPU tuvalini milisaniyeler içinde günceller, alttaki değişmeyen katmanlar önbellekten okunur.\n\n"
            "Özgürce dene — Ctrl+Z / Ctrl+Shift+Z ile istediğin an Geri Al veya İleri Al."
        ),
        "tour_s4_tip": "Yapını bozmadan sonsuz varyasyon denemek için Seed yanındaki 'Rastgele' düğmesine bas.",
        "tour_s5_title": "4. Dikiş Kontrolü (3×3) ve 3D PBR Önizleme",
        "tour_s5_body": (
            "Üst çubuktan (veya 1, 2, 3 tuşlarıyla) anında görünüm değiştir:\n"
            "• 2D Tekli (1) — imleç altındaki UV ve RGBA32F değerlerini incele\n"
            "• 2D 3×3 Tiling (2) — dikişsizliği kontrol et (G ile dikiş çizgileri)\n"
            "• 3D PBR (3) — sol tıkla döndür, sağ tıkla ışığı çevir, .OBJ/.GLB model sürükle!"
        ),
        "tour_s5_tip": "Üstteki KANAL çubuğuyla Height, Albedo, Normal, Roughness, AO ve Metallic haritalarını tek tek gör.",
        "tour_s6_title": "5. Otomatik PBR Harita Türetme",
        "tour_s6_body": (
            "Normal, Roughness veya AO haritalarını tek tek çizmen gerekmez! "
            "'PBR Türetme' sekmesinden Sobel/Scharr Normal gücünü, OpenGL/DirectX yönünü, "
            "pürüzlülük (Roughness), Metallic, AO derinliği ve Albedo renk tonlarını canlı ayarla."
        ),
        "tour_s6_tip": "3D PBR görünümü (3 tuşu) açıkken Normal Gücü ve Roughness ile oynayarak ışık tepkisini canlı izle.",
        "tour_s7_title": "6. Hazır Şablonlarla Hızlı Başla",
        "tour_s7_body": (
            "Nereden başlayacağını bilemiyorsan 'Şablonlar' sekmesinden hazır materyallere tıkla "
            "(Paslı Metal, 64×64 Piksel Çimen, Yıpranmış Afiş Kağıdı, Kırık Bazalt).\n\n"
            "Katman dizilimini inceleyerek nasıl yapıldığını gör, düzenle veya kendi grafiğini şablon olarak kaydet!"
        ),
        "tour_s7_tip": "Şablonlar %100 tahribatsız .json reçeteleridir — tek tıkla sıfırdan düzenlenebilir.",
        "tour_s8_title": "7. PBR Paketleri, Batch Seed ve Flipbook Dışa Aktar",
        "tour_s8_body": (
            "Unreal, Unity, Blender, Godot veya afiş tasarımına hazır mısın?\n"
            "• Dışa Aktar (Ctrl+E) — Unreal ORM, Unity HDRP, Özel R/G/B/A; 4K'ya kadar 8/16-bit PNG, TGA & TIFF\n"
            "• Batch Seed (Ctrl+B) — tek tıkla 10–200 benzersiz Seed varyasyonu\n"
            "• Flipbook (Ctrl+Shift+F) — u_time döngü animasyonu ve Sprite Sheet"
        ),
        "tour_s8_tip": "Tüm dışa aktarımlar arayüzü dondurmadan arka planda çalışır. İstediğin zaman F1 veya '? Rehber' ile bu turu tekrar açabilirsin!",
    },
}


_PRESET_EN: dict[str, tuple[str, str]] = {
    "rusted_metal": (
        "Rusted Metal",
        "3D PBR metallic surface layered with Perlin/Voronoi corrosion and rust gradient.",
    ),
    "pixel_grass_64": (
        "64×64 Pixel Grass",
        "Resolution-locked 64×64 retro pixel grass with Bayer dithering and PICO-8/GameBoy palette.",
    ),
    "worn_poster_paper": (
        "Worn Poster Paper",
        "Aged poster stock combining fiber grain, fold creases, and subtle film grain.",
    ),
    "fractured_basalt": (
        "Fractured Basalt Rock",
        "High-contrast cracked volcanic basalt built with Voronoi Edge Distance & Height Blend.",
    ),
    "mkc_halftone_poster": (
        "MKC Halftone Poster",
        "High-contrast Burnt Orange on Space Black halftone dot pattern for poster graphics.",
    ),
    "alpha_grunge_overlay": (
        "Transparent Grunge Overlay",
        "Distressed alpha-transparent grunge texture ready for graphic & UI overlays.",
    ),
}

_PACKER_EN: dict[str, tuple[str, str]] = {
    "unreal_orm": (
        "Unreal Engine / glTF (ORM)",
        "Albedo, DirectX Normal (-Y), packed ORM (R:AO, G:Roughness, B:Metallic), and Height.",
    ),
    "unity_standard": (
        "Unity Standard / URP (Metallic+Smoothness)",
        "Albedo, OpenGL Normal (+Y), Metallic(R)+Smoothness(A), AO, and Height.",
    ),
    "unity_hdrp": (
        "Unity HDRP (Mask Map)",
        "BaseMap, OpenGL Normal (+Y), and HDRP MaskMap (R:Metallic, G:AO, B:1, A:Smoothness).",
    ),
    "pbr_separate": (
        "Standard Separate PBR (Blender / Godot)",
        "Individual Albedo, OpenGL Normal (+Y), Roughness, Metallic, AO, and Height maps.",
    ),
    "graphic_overlay": (
        "Graphic Design / Poster (Alpha Overlay RGBA)",
        "Full RGBA composite preserving transparency for grunge overlays and print graphics.",
    ),
    "pixel_art_sprite": (
        "Pixel Art (Locked Resolution RGBA)",
        "Crisp RGBA sprite/tile output honoring Nearest-Neighbor pixel art layers.",
    ),
    "custom_packed": (
        "Custom Channel Packing (R/G/B/A)",
        "Assign any PBR or composite source (with optional inversion) to R, G, B, and A.",
    ),
}

_CATEGORY_KEYS: dict[str, str] = {
    "Tümü": "cat_all",
    "3D PBR": "cat_3d",
    "Pixel Art": "cat_pixel",
    "Afiş / 2D": "cat_poster",
    "Özel": "cat_custom",
}


def tr(key: str, **kwargs: Any) -> str:
    """Look up localized string for the current UI language."""
    lang_map = _TRANSLATIONS.get(_current_language, _TRANSLATIONS[DEFAULT_LANGUAGE])
    template = lang_map.get(key) or _TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)
    if kwargs:
        try:
            return template.format(**kwargs)
        except (KeyError, ValueError):
            return template
    return template


def tr_preset_name(preset_id: str, fallback: str) -> str:
    if _current_language == "en" and preset_id in _PRESET_EN:
        return _PRESET_EN[preset_id][0]
    return fallback


def tr_preset_desc(preset_id: str, fallback: str) -> str:
    if _current_language == "en" and preset_id in _PRESET_EN:
        return _PRESET_EN[preset_id][1]
    return fallback


def tr_category(cat_id: str) -> str:
    key = _CATEGORY_KEYS.get(cat_id)
    return tr(key) if key else cat_id


def tr_pack_preset_name(preset_id: str, fallback: str) -> str:
    if _current_language == "en" and preset_id in _PACKER_EN:
        return _PACKER_EN[preset_id][0]
    return fallback


def tr_pack_preset_desc(preset_id: str, fallback: str) -> str:
    if _current_language == "en" and preset_id in _PACKER_EN:
        return _PACKER_EN[preset_id][1]
    return fallback


def tr_flipbook_mode(mode_value: str) -> str:
    return tr("fb_mode_sheet") if mode_value == "sprite_sheet" else tr("fb_mode_seq")
