# Changelog

All notable changes to **MKC's Material Lab** (`mkc-material-lab`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.2.0] — 2026-12-30

### Added
- **Interactive Spotlight Guided Tour (`ui/onboarding_tour.py`):**
  - 8-step first-run onboarding walkthrough explaining how to build 3D PBR, Pixel Art, and graphic design materials from scratch using a dimmed Space Black scrim, Burnt Orange spotlight cutout, and smart non-overlapping floating cards.
  - Auto-opens on first launch (`~/.config/mkc-material-lab/ui_state.json`) and can be replayed anytime via the top **`? Guide`** button, **`Help → Start Interactive Guide`**, or **`F1`** (supports arrow keys, `Enter`, and `Esc`).
- **English-First Bilingual EN / TR Interface (`ui/i18n.py`):**
  - Always launches in **English (`en`)** by default with an instant zero-restart **`EN | TR`** toggle in the header ribbon and **`Help → Language`** menu.
  - Live-retranslates all menus, panels, presets, 3D HUD, Export/Batch/Flipbook dialogs, and the active onboarding tour overlay.
- **Automated Tests (`tests/test_phase8_onboarding_i18n.py`):**
  - Added tests verifying English-first startup, live EN/TR retranslation, first-run auto-tour persistence, non-overlapping spotlight geometry, and replay behavior (total: **60 passing tests**).

---

## [1.1.0] — 2026-12-30

### Added
- **Parametric Geometric Generator (`brick_grid`, `shaders/brick_grid.frag`):**
  - 4 toroidal seamless pattern modes: **Brick / Running Bond**, **Grid / Tile**, interlocking 2:1 **Herringbone**, and dual-lattice **Hex** SDF.
  - Parameters for `rows`, `cols`, aspect-equalized `mortar_width`, `bevel`, `row_offset`, per-tile seeded `height_variation`, and toroidal fBM `edge_wear`.
- **Core Manipulation Filters (`LayerCategory.FILTER`):**
  - **Levels / Contrast (`levels`, `shaders/levels.frag`):** `in_black`, `in_white`, midtone `gamma`, `out_black`, `out_white`, `invert`, and `clamp` toggle (disabling clamp preserves `RGBA32F` HDR headroom).
  - **Warp / Distort (`warp_distort`, `shaders/warp_distort.frag`):** Toroidal seamless domain warping with `intensity`, `scale`, `octaves`, `angle`, `anisotropy`, `seed`, and seamless `u_time` animation looping.
  - **Transform (`transform`, `shaders/transform.frag`):** Toroidal seamless `scale_x`, `scale_y`, `rotation` (degrees), `offset_x`, `offset_y`, and integer `tile_repeat`.
- **Full Undo / Redo History (`ui/undo.py`):**
  - `QUndoStack` history manager (200 steps) wired to the new **Düzenle** menu (`Ctrl+Z`, `Ctrl+Shift+Z`, `Ctrl+Y`).
  - Covers layer add, delete, duplicate, drag-and-drop/arrow reorder, visibility, blend mode, opacity, height contrast, seed, rename, parameter edits, reset, resolution, and PBR derivation settings.
  - Continuous slider drags coalesce via `mergeWith` into a single undo step while preserving upstream GPU VRAM checkpoints.
- **Non-Blocking Async Export, Batch Seed & Flipbook (`ui/export_worker.py`):**
  - `QThread` background worker isolating all 2K/4K Material Export, Batch Seed, and Flipbook renders on a dedicated thread-local ModernGL EGL context — never disturbing the main GUI thread's OpenGL/EGL context.
  - Live `QProgressBar`, step-by-step status text, and cooperative **İptal (Cancel)** support (`ExportCancelledError`) across `ExportDialog`, `BatchSeedDialog`, and `FlipbookDialog` while keeping `core/` and `exporters/` 100% independent of `PySide6`.
- **KDE Plasma / Linux Desktop Launcher (`mkc-material-lab.desktop`):**
  - XDG `.desktop` application menu launcher template wired with the MKC logo mark (`assets/mkc_logo.png`) and Wayland `StartupWMClass`.
- **Automated Regression Tests (`tests/test_phase7_v1_1.py`):**
  - 8 new tests covering toroidal seamlessness for all 4 `brick_grid` modes, `levels` HDR precision, `warp_distort` looping, `transform` tiling/rotation, `QUndoStack` slider merging, and async `QThread` export + cancellation (total: **58 passing tests**).

### Changed
- Updated `README.md` with v1.1.0 features, shortcuts, KDE Plasma launcher installation steps, and updated screenshots.

---

## [1.0.0] — 2026-12-30

### Added
- **RGBA32F GPU Compute Engine (`core/`):** PySide6-independent ModernGL offscreen EGL engine with Ping-Pong framebuffers, per-layer Dirty-Flag checkpoint caching, and non-destructive `.json` projects.
- **Procedural & Image/Vector Shaders:** Seamlessly tileable Perlin/Simplex/fBM & Voronoi/Worley generators, 6 blend modes (Normal, Multiply, Add, Screen, Overlay, Height Blend), External Image input with Frequency-Separation De-Lighting & Auto-Seamless, and 3-tier SVG Mask / Embossed Badge / Worn Decal layer.
- **Real-Time PBR Derivation & 3D Studio Preview:** Automatic Albedo, Sobel/Scharr Normal (OpenGL/DirectX), Roughness, Metallic, and Horizon-Based AO; 4× MSAA Cook-Torrance GGX 3D preview on Sphere, Cube, and custom drag-and-drop **`.OBJ` / `.GLB`** meshes with rotatable key light.
- **Pixel Art & Graphic Design Modes:** Resolution-locked Pixel Art (16–128 px, Nearest-Neighbor, Quantization + Bayer 2×2/4×4/8×8 Dithering), Color Ramp (Lospec `.hex`/`.gpl`/`.pal` 1D LUT), Halftone, Film Grain, and Alpha Grunge/Overlay.
- **Channel Packer & Multi-Format Export (`exporters/`):** 7 presets (Unreal ORM, Unity Standard/URP, Unity HDRP, Separate PBR, Alpha Overlay, Pixel Art, Custom R/G/B/A) with true 8/16-bit PNG, TGA, and 8/16-bit TIFF writers up to 4K.
- **Workflow Accelerators & Custom GLSL Plugins:** GPU-previewed Preset Library (6 built-in + custom JSON presets), Batch Seed (1–200 variations), seamless `u_time` playback & Flipbook / Sprite Sheet exporter, and external `.frag` Custom GLSL layers with automatic uniform discovery and live compile logs.
- **Workstation UI (`ui/`):** Space Black `#08090D`, Burnt Orange `#EA580C`, and Mellow White `#F1EDE6` dark theme with responsive controls and 50 automated tests.
