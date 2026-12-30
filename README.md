<div align="center">
  <img src="assets/mkc_logo.png" alt="MKC Logo" width="128" />
  <h1>MKC's Material Lab</h1>
  <p><strong>AI-Free, GPU-Accelerated Procedural Texture &amp; PBR Material Workstation</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Version-v1.2.0-EA580C?style=for-the-badge" alt="Version v1.2.0" />
    <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
    <img src="https://img.shields.io/badge/PySide6-Qt6-41CD52?style=for-the-badge&logo=qt&logoColor=white" alt="PySide6" />
    <img src="https://img.shields.io/badge/ModernGL-OpenGL%203.3%20Core-EA580C?style=for-the-badge&logo=opengl&logoColor=white" alt="ModernGL" />
    <img src="https://img.shields.io/badge/Pipeline-RGBA32F%20GPU-1C202D?style=for-the-badge" alt="RGBA32F GPU" />
    <img src="https://img.shields.io/badge/AI%20%2F%20Cloud-0%25%20Local%20Math-22C55E?style=for-the-badge" alt="100% AI-Free" />
  </p>

  <p>
    A local-only, non-destructive desktop material &amp; texture studio for <strong>3D PBR game development</strong>, <strong>Pixel Art</strong>, and <strong>graphic design</strong> — powered purely by deterministic GLSL 330 shaders, 32-bit float (<code>RGBA32F</code>) Ping-Pong framebuffers, and local image/vector processing. Zero AI models, zero cloud APIs, zero scraping.
  </p>
</div>

---

## Showcase

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/screenshots/custom_3d_model.png" alt="3D PBR Custom .OBJ/.GLB Preview" /><br />
        <sub><strong>Real-Time 3D PBR Preview &amp; Custom .OBJ / .GLB Meshes</strong> — Cook-Torrance GGX lighting, rotatable key light, and true-UV model inspection</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/screenshots/custom_glsl_loop.png" alt="Custom GLSL Shader &amp; Looping u_time Playback" /><br />
        <sub><strong>Custom GLSL <code>.frag</code> Layers &amp; Seamless <code>u_time</code> Loops</strong> — Auto-discovered uniform sliders, live compile console, and timeline scrubber</sub>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="docs/screenshots/brick_warp_undo.png" alt="Brick / Grid / Hex + Warp / Distort + Levels &amp; Undo/Redo" /><br />
        <sub><strong>v1.1.0 Geometric Patterns, Warp/Distort &amp; Levels</strong> — Toroidal Brick/Herringbone/Hex, domain warping, and full <code>QUndoStack</code> Undo/Redo</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/screenshots/async_export_dialog.png" alt="Non-Blocking Async Channel Packer &amp; Multi-Format Exporter" /><br />
        <sub><strong>Non-Blocking Async Export &amp; Channel Packer</strong> — Isolated thread-local EGL worker, live progress bar, safe Cancel, and 8/16-bit PNG, TGA &amp; TIFF up to 4K</sub>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="docs/screenshots/presets_library.png" alt="GPU Preset Library &amp; Lospec Palettes" /><br />
        <sub><strong>GPU Preset Library &amp; Workflow Accelerators</strong> — Built-in &amp; user JSON templates, Lospec palettes, SVG embossed badges, and Batch Seed</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/screenshots/flipbook_dialog.png" alt="Flipbook / Sprite Sheet Exporter" /><br />
        <sub><strong>Flipbook / Sprite Sheet Exporter</strong> — Seamless <code>u_time</code> loop atlases (4×4, 8×8, custom) and numbered sequences for any PBR channel</sub>
      </td>
    </tr>
  </table>
</div>

---

## Core Highlights

### 100% Local, Non-Destructive `RGBA32F` GPU Engine
- **32-Bit Float Precision:** Every intermediate layer, blend pass, and PBR derivation stays in `RGBA32F` framebuffers — eliminating 8-bit height banding and stair-step artifacts in Normal maps.
- **Ping-Pong FBO + Dirty-Flag Checkpoint Caching:** Editing layer *k* skips all upstream layers `0..k-1` from VRAM checkpoints and recomputes only layer *k* and above.
- **Non-Destructive `.json` Projects:** Project files store zero pixel data — only resolution, layer stack order, blend modes, opacities, seeds, parameters, custom GLSL uniforms, and PBR settings.
- **Linux Wayland First, Cross-Platform Ready:** Native ModernGL EGL offscreen rendering (no X11 `DISPLAY` required on Wayland/Arch/CachyOS/KDE) with full cross-platform Qt6 UI.

### Generators, Filters & Blend Modes
| Category | Included Shaders / Modes |
| :--- | :--- |
| **Procedural Generators** | **Perlin / Simplex / fBM** (Standard, Ridged, Billow — seamlessly tileable + `u_time` looping) · **Voronoi / Worley** (F1, F2, F2-F1, Edge Distance, Cell ID; Euclidean / Manhattan / Chebyshev + `u_time` looping) · **Brick / Grid / Hex** (Running Bond, Grid/Tile, 2:1 Herringbone, Hex SDF — rows/cols, mortar width &amp; bevel, row offset, height variation, procedural edge wear) |
| **Core Manipulation Filters** | **Levels / Contrast** (`in_black`, `in_white`, midtone `gamma`, `out_black`, `out_white`, `invert`, HDR `clamp` toggle) · **Warp / Distort** (toroidal domain warping with `intensity`, `scale`, `octaves`, `angle`, `anisotropy`, `u_time` looping) · **Transform** (toroidal `scale_x`/`scale_y`, `rotation`, `offset_x`/`offset_y`, integer `tile_repeat`) |
| **Local Image & Vector** | **External Image + De-Lighting + Auto-Seamless** (Frequency-Separation separable Gaussian high-pass shadow/highlight removal + 4-quadrant offset edge blending) · **SVG / Mask Layer** (Crisp Mask, Gaussian-beveled Embossed Badge Height/Normal, procedurally chipped Worn Decal) |
| **Custom GLSL Plugin Layer** | Drop any external `.frag` shader without recompiling — auto-discovers `float`, `int`, `bool`, `vec3` uniforms (with inline `// min=... max=... default=... step=...` metadata), supports optional `uniform sampler2D u_input;` filter mode, live **Derle** reload, and non-crashing GLSL compile log |
| **Style & Design Filters** | **Pixel Art** (16/32/64/128 lock, Nearest-Neighbor, Quantization + Bayer 2×2/4×4/8×8 Dithering) · **Color Ramp** (Smooth/Stepped 1D `RGBA32F` LUT) · **Halftone** (Circle/Diamond/Line, CMYK/Ink-Paper) · **Film Grain** · **Alpha Grunge / Overlay** |
| **Blend Modes** | `Normal`, `Multiply`, `Add` (preserves `>1.0` float headroom), `Screen`, `Overlay`, `Height Blend` (adjustable contrast) |

### Real-Time PBR Derivation & 3D Studio Viewport
- **Automatic PBR Maps from Height/Composite:** **Albedo**, **Normal** (3×3 Sobel & Scharr, OpenGL `+Y` / DirectX `-Y`), **Roughness**, **Metallic**, and multi-directional **Horizon-Based AO**.
- **3-Mode Viewport (`1` / `2` / `3`):** Instant zero-lag switching between **2D Single**, **2D 3×3 Seamless Tiling** (with seam guides `G` and live UV/`RGBA32F` pixel probe), and **3D PBR Preview** (4× MSAA Cook-Torrance GGX, ACES filmic tonemapping, rotatable key light, `1×/2×/3×` UV repeat).
- **Custom 3D Model Testing (`.OBJ` & `.GLB`):** Drag and drop Wavefront `.OBJ` or binary glTF 2.0 `.GLB` meshes directly onto the 3D viewport to inspect your procedural material on true model UVs (pure Python + NumPy parser with node TRS/matrix hierarchy, smooth normals, Gram-Schmidt tangents, and double-sided safety).

### Workflow Accelerators & Production Export
- **Interactive Spotlight Guided Tour (`F1` / `? Guide`):** 8-step first-run walkthrough showing how to build materials from scratch — replayable anytime.
- **Live Bilingual UI (`EN` / `TR`):** Always starts in English by default with instant zero-restart switching between English and Turkish in the header bar or `Help → Language`.
- **Full Undo / Redo (`Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y`):** `QUndoStack` history (200 steps) covering layer CRUD, drag-and-drop reordering, visibility, blend/opacity, parameters (slider drags coalesce via `mergeWith` into a single undo step), and PBR settings.
- **Non-Blocking Async GPU Export (`QThread`):** Material Export, Batch Seed, and Flipbook run on a dedicated worker thread with its own isolated thread-local ModernGL EGL context — keeping the UI responsive with live progress bars, step messages, and safe mid-run cancellation.
- **Preset Library:** 6 built-in GPU-previewed templates (`Paslı Metal`, `64×64 Piksel Çimen`, `Yıpranmış Afiş Kağıdı`, `Kırık Bazalt Kaya`, `MKC Halftone Afiş`, `Şeffaf Grunge Overlay`) plus save/delete your own non-destructive `.json` presets.
- **Lospec Palette Import:** Drag & drop `.hex`, GIMP `.gpl`, JASC `.pal`, or RIFF `.pal` files directly into Color Ramp or Pixel Art layers (shared 1D `RGBA32F` GPU LUT up to 256 colors).
- **Channel Packer & Multi-Format Export (`Ctrl+E`):** 7 presets (**Unreal / glTF ORM**, **Unity Standard/URP**, **Unity HDRP Mask Map**, **Blender / Godot Separate PBR**, **Graphic Alpha Overlay**, **Pixel Art Sprite**, **Custom R/G/B/A**) across **PNG 8-bit**, **true PNG 16-bit (RGB/RGBA)**, **TGA**, **TIFF 8-bit**, and **true TIFF 16-bit (RGB/RGBA)** up to **4096×4096**.
- **Batch Seed (`Ctrl+B`):** Export 1–200 distinct seed variations from the same layer graph in one click.
- **Flipbook / Sprite Sheet (`Ctrl+Shift+F`):** Preview seamless `u_time ∈ [0, 1)` loops with Play/Pause & FPS controls and export `2×2` / `4×4` / `6×6` / `8×8` / custom Sprite Sheet atlases or numbered Image Sequences for any PBR channel.

---

## Drag & Drop Support

Drop local files anywhere onto the main window (or `.OBJ`/`.GLB` onto the 3D viewport):

| File Type | Action |
| :--- | :--- |
| `.json` | Opens a non-destructive MKC's Material Lab project |
| `.png`, `.jpg`, `.jpeg`, `.tga`, `.tif`, `.tiff`, `.webp`, `.bmp` | Loads into an `Image Input` layer (ready for De-Lighting & Auto-Seamless) |
| `.svg` | Loads into an `SVG Mask` layer (Mask / Embossed Badge / Worn Decal) |
| `.hex`, `.gpl`, `.pal` | Imports a Lospec palette into the active `Color Ramp` or `Pixel Art` layer |
| `.obj`, `.glb` | Loads the custom 3D mesh and switches to `3D PBR` UV preview |
| `.frag`, `.glsl` | Adds/updates a `Custom GLSL` layer, parses uniforms, and live-compiles |

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `1` / `2` / `3` | Switch Viewport: **2D Single** / **2D 3×3 Tiling** / **3D PBR** |
| `G` | Toggle 3×3 Tiling seam guides |
| `F` | Fit 2D canvas / reset 3D camera & light |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` | New / Open / Save `.json` project |
| `Ctrl+Z` / `Ctrl+Shift+Z` (`Ctrl+Y`) | Undo / Redo (with automatic slider drag coalescing) |
| `Ctrl+E` | Open Async Channel Packer & Multi-Format Export Dialog |
| `Ctrl+B` | Open Batch Seed Variation Exporter |
| `Ctrl+Shift+F` | Open Flipbook / Sprite Sheet Exporter |
| `Ctrl+Shift+E` | Quick PNG export of active channel |
| `Ctrl+D` / `Delete` | Duplicate / Delete selected layer |
| `F1` | Open / replay Interactive Guided Tour |

---

## Architecture

```text
mkc-material-lab/
├── main.py                  # Desktop GUI entry point
├── mkc-material-lab.desktop # KDE Plasma / XDG desktop launcher template
├── CHANGELOG.md             # Release history (v1.0.0 → v1.1.0)
├── assets/                  # MKC logo mark
├── core/                    # PySide6-independent ModernGL RGBA32F compute engine
│   ├── context.py           # EGL/OpenGL 3.3 offscreen context & dynamic fullscreen VAO
│   ├── fbo.py               # RGBA32F RenderTarget, PingPongFBO & checkpoint LayerCache
│   ├── engine.py            # Dirty-flag evaluation, De-Lighting, LUTs, SVG bevel, custom GLSL
│   ├── pbr.py               # Sobel/Scharr Normal, Roughness, Metallic, Horizon AO, Albedo
│   ├── preview3d.py         # Cook-Torrance GGX 3D PBR Sphere / Cube / Custom mesh renderer
│   ├── mesh_loader.py       # Pure Python + NumPy Wavefront .OBJ & binary glTF 2.0 .GLB loader
│   ├── custom_glsl.py       # External .frag parser & automatic uniform-to-UI schema discovery
│   ├── palette.py           # Lospec .hex / .gpl / JASC & RIFF .pal parser
│   ├── svg_loader.py        # 3-tier UI-independent SVG rasterizer
│   ├── presets.py           # Built-in & user non-destructive preset library
│   ├── layer.py / schema.py # Declarative layer specs, parameters, and dirty flags
│   └── project.py           # Non-destructive .json project persistence
├── exporters/               # PySide6-independent export pipelines
│   ├── packer.py            # 7 industry channel-packing presets & custom R/G/B/A slots
│   ├── formats.py           # 8/16-bit PNG (true RGB/RGBA), TGA, 8/16-bit TIFF encoders
│   ├── pipeline.py          # Multi-map high-resolution (2K/4K) exporter
│   ├── batch.py             # Multi-seed batch variation exporter
│   └── flipbook.py          # Looping u_time Sprite Sheet & Image Sequence exporter
├── shaders/                 # 25 GLSL 330 core shaders (+ examples/custom_plasma_loop.frag)
├── ui/                      # PySide6 MKC workstation UI (incl. QUndoStack & QThread ExportWorker)
└── tests/                   # 60 automated GPU, exporter, parser, undo, async & i18n/tour tests
```

---

## Quick Start

### Prerequisites
- **Python 3.12+**
- OpenGL **3.3 Core Profile** compatible GPU (Linux Wayland/EGL supported out of the box)

### Installation & Launch

```bash
git clone https://github.com/Mekace/mkc-material-lab.git
cd mkc-material-lab

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
python main.py
```

### KDE Plasma / Linux Application Menu Launcher

Install the included [mkc-material-lab.desktop](mkc-material-lab.desktop) entry with your cloned directory path so **MKC's Material Lab** appears in KDE Plasma / XDG application menus with the MKC icon:

```bash
mkdir -p ~/.local/share/applications
sed "s|__PROJECT_DIR__|$(pwd)|g" mkc-material-lab.desktop \
  > ~/.local/share/applications/mkc-material-lab.desktop
update-desktop-database ~/.local/share/applications 2>/dev/null || true
```

### Running the Test Suite

```bash
# Headless Linux / Wayland
QT_QPA_PLATFORM=offscreen pytest -v

# Standard desktop
pytest -v
```

---

<div align="center">
  <p><strong>MKC — Mehmet Efe Çelik</strong> · <a href="https://mekace.dev">mekace.dev</a></p>
  <p><em>Build. Ship. Repeat.</em></p>
</div>
