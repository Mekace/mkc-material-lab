# MKC's Material Lab (`mkc-material-lab`) — Kapsamlı Proje Hafızası ve Mühendislik Raporu (`memory.md`)

> **Son Güncelleme:** 2026-12-30  
> **Proje Durumu:** 6 / 6 Faz Tamamlandı · 50 / 50 Pytest Geçti · 27 Görsel Doğrulama Çıktısı Denetlendi  
> **Kod Tabanı Ölçeği:** 60 kaynak/test/shader dosyası · **16.373 satır** (Python + GLSL 330 core)

---

## 1. Proje Özeti, Kısıtlamalar ve Çalışma Ortamı

### 1.1 Kimlik ve Amaç
- **Uygulama Başlığı:** MKC's Material Lab
- **Depo / Paket Adı:** `mkc-material-lab`
- **Yaratıcı / Stüdyo:** MKC — Mehmet Efe Çelik (`mekace.dev`)
- **Amaç:** Oyun geliştirme (3D PBR, 2D, Pixel Art) ve grafik tasarım (afiş, kaplama, overlay) için tamamen **matematiksel algoritmalar** ve **yerel görüntü işleme** tabanlı, GPU hızlandırmalı, tahribatsız (non-destructive) masaüstü doku ve materyal üretim aracı.

### 1.2 Kesin Kısıtlamalar (Tümü Korundu)
1. **Sıfır AI/ML ve Sıfır Ağ Erişimi:** Hiçbir yapay zeka modeli, harici API çağrısı veya internetten görsel çekme (scraping) eklenmedi. Tüm dokular deterministik GLSL matematik formülleri ve kullanıcının yerel dosyaları (`.png/.jpg`, `.svg`, `.hex/.gpl/.pal`, `.obj/.glb`, `.frag`) üzerinden üretilir.
2. **CLI Modu Yok:** Uygulama yalnızca yerel masaüstü GUI uygulamasıdır (`main.py`).
3. **32-Bit Float (`RGBA32F`) Hassasiyet:** Tüm ara katman hesaplamaları ve PBR türetme hedefleri 8-bit renk basamaklanmasını (banding) ve yükseklik kaybını önlemek için 32-bit kayan noktalı (`RGBA32F`) GPU framebuffer'larında tutulur.
4. **Tahribatsız `.json` Proje Formatı:** Proje dosyaları piksel verisi içermez; yalnızca çözünürlüğü, katman sırasını, blend modlarını, opaklıkları, seed'leri, şema parametrelerini, özel GLSL uniform değerlerini ve PBR ayarlarını saklar.
5. **Katı Faz Disiplini:** 6 faz sırasıyla geliştirildi, her faz birim/UI testleri ve ekran görüntüsü denetimiyle doğrulanmadan bir sonraki faza geçilmedi.

### 1.3 Doğrulanmış Donanım ve Yazılım Ortamı
- **İşletim Sistemi:** Linux (Arch/CachyOS, Wayland/KDE uyumlu; `DISPLAY` olmadan EGL offscreen çalışır)
- **GPU / Sürücü:** NVIDIA GeForce RTX 3050 6GB Laptop GPU · OpenGL 3.3.0 Core (`moderngl` EGL backend)
- **Python Ortamı (`.venv`):** CPython `3.12.16`
- **Bağımlılıklar:** `PySide6 6.12.1` (`QtSvg` dahil), `ModernGL 5.13.0` (`glcontext 3.3.0`), `NumPy 2.6.0`, `Pillow 13.0.0`, `pytest 9.2.0`

---

## 2. Global Marka Kimliği (`MKC`) ve Arayüz Zanaatı (`emil-design-eng`)

Faz 3 başında kullanıcının paylaştığı MKC marka sayfası ve şeffaf M-Mark logosu **tüm kişisel projelerde otomatik uygulanmak üzere global hafızaya** kaydedildi:
- **Global Kural Dosyası:** `/home/mekace/.gemini/config/GEMINI.md`
- **Global Varlıklar:** `/home/mekace/.gemini/config/assets/mkc_logo.png`, `/home/mekace/.gemini/config/assets/mkc_brand_sheet.png`
- **Proje Logosu:** `assets/mkc_logo.png`

### Neyi Neden Seçtik?
| Tasarım Kararı | Uygulama (`ui/theme.py`) | Neden? |
| --- | --- | --- |
| **Renk Paleti** | **Space Black** `#08090D` zemin, **Burnt Orange** `#EA580C` vurgu (hover `#F97316`, active `#C2410C`), **Mellow White** `#F1EDE6` birincil metin | Yüksek kontrastlı mühendislik blueprint hissini MKC'nin özgün marka kimliğiyle birleştirmek; dokuların gerçek rengini bozmadan koyu nötr stüdyo çerçevesi sağlamak. |
| **Tipografi Hiyerarşisi** | Başlıklar: `Chakra Petch` · Arayüz: `Plus Jakarta Sans` · Teknik sayı/UV/parametreler: `JetBrains Mono` / `Fira Code` (Linux yedekleri: `Noto Sans`, `DejaVu Sans Mono`) | Teknik araçlarda okunabilirlik ve hizalı monospace sayısal göstergeler sağlamak; sistemde font yoksa temiz geriye dönüş yapmak. |
| **Emil Kowalski Zanaatı (`emil-design-eng`)** | `_EmilCraftProxyStyle` (`SH_ToolTip_WakeUpDelay=360ms`, `FallAsleepDelay=1400ms`), anında tepki veren mod/kısayol geçişleri (animasyonsuz 0ms), dokunsal `:pressed` durumları, görsel ekran görüntüsü denetimi | Günde 100+ kez basılan görünüm/kanal geçişlerinde animasyon gecikmesi yaratmamak; ilk tooltip yanlışlıkla açılmasın ama araç çubuğunda gezinirken diğerleri anında açılsın. |

---

## 3. Çekirdek Mimari Kararlar (Neyi Neden Yaptık?)

### 3.1 `core/` ve `exporters/` Paketlerinin `PySide6`'dan Tam Bağımsızlığı
- **Ne Yapıldı:** Tüm GPU motoru (`core/`), PBR türetme, 3D önizleme, SVG/palet/mesh ayrıştırıcılar ve dışa aktarım boru hatları (`exporters/`) sıfır Qt bağımlılığıyla yazıldı. Bu kural `test_core_is_independent_of_pyside6`, `test_core_project_is_independent_of_pyside6` ve `test_exporters_are_independent_of_pyside6` testleriyle sürekli denetlenir.
- **Neden:** Motoru arayüz kilidinden ayırmak, headless ortamda (Wayland/CI/test) hızla doğrulamak, ileride farklı ön yüz veya dışa aktarım boru hatlarına sıfır değişiklikle bağlayabilmek.

### 3.2 32-Bit Float (`RGBA32F`) Ping-Pong Framebuffer Mimarisi
- **Ne Yapıldı:** `core/fbo.py` içinde iki adet `RGBA32F` hedef (`PingPongFBO`) dönüşümlü okuma/yazma yapar; her katman kendi `source` hedefini üretir, `blend.frag` ile `read` üzerine harmanlayıp `write`'a yazar ve `swap()` ile ilerler.
- **Neden:** 8-bit ara tamponlar çok katmanlı gürültü toplamalarında (özellikle `Add`, `Height Blend` ve sonrasında **Sobel/Scharr Normal Map** türevlerinde) merdivenleşme (banding) ve normal haritasında yapay basamak çizgileri oluşturur. 32-bit float ara katmanlarda `>1.0` dinamik aralığı bile korur.

### 3.3 Dirty Flag + Katman Kontrol Noktası (Checkpoint) Önbelleği
- **Ne Yapıldı:** Her `Layer` iki ayrı kirli bayrak taşır: `source_dirty` (shader çıktısı) ve `composite_dirty` (harmanlama). `LayerCache`, her katman sonrasında oluşan birleşik görüntüyü VRAM'de saklar (`enable_checkpoints=True`).
- **Neden:** 5 katmanlı bir grafikte 4. katmanın opaklığı veya parametresi oynatıldığında 1–3. katmanlar yeniden hesaplanmaz (`skipped_layers`); sadece 4. katmandan yukarısı hesaplanır. `enable_checkpoints=False` seçeneği ise tek seferlik 2K/4K dışa aktarım, Batch Seed ve Flipbook render'larında VRAM tasarrufu sağlar.

### 3.4 Linux Wayland / Çoklu EGL Bağlam Güvenliği
- **Ne Yapıldı:** `GLContextManager` Linux'ta önce `backend="egl"` dener ve `make_current()` (`ctx.__enter__()`) yöntemi sunar. `RenderTarget._ensure_current()` okuma/temizleme öncesinde bağlamı garanti eder; geçici yüksek çözünürlüklü export/batch/flipbook motorları kapandıktan sonra ana pencere bağlamı `engine.gl_context.make_current()` ile geri yüklenir.
- **Neden:** Wayland ortamında X11 `DISPLAY` yoktur; ayrıca aynı iş parçacığında ikinci bir `ComputeEngine` oluşturmak (örn. 4K export veya Flipbook) mevcut EGL bağlamını değiştirir ve geri bağlanmazsa ana viewport siyah/bozuk piksel okur.

### 3.5 Dış Bağımlılık Patlamasından Kaçınan Yerel Çözücüler
- **Ne Yapıldı:** Gerçek 16-bit RGB/RGBA PNG ve TIFF yazıcıları (`exporters/formats.py`), Lospec `.hex`/`.gpl`/JASC+RIFF `.pal` ayrıştırıcısı (`core/palette.py`), 3 kademeli SVG rasterizasyonu (`core/svg_loader.py`), `.OBJ` ve ikili glTF 2.0 `.GLB` ayrıştırıcısı (`core/mesh_loader.py`) harici C/3D paketleri (Assimp, Trimesh, Cairo, OpenCV vb.) eklenmeden saf Python + NumPy + mevcut QtSvg/Pillow ile yazıldı.
- **Neden:** Arch/CachyOS ve çapraz platform kurulumlarında kırılgan sistem kütüphanesi bağımlılıklarını sıfırlamak, tam kontrol ve deterministik hata yönetimi elde etmek.

---

## 4. Faz Faz Geliştirme Günlüğü (Ne Yapıldı, Neden Yapıldı, Hangi Sorunlar Çözüldü?)

### Faz 1 — Çekirdek Motor ve Proje İskeleti ✅
**Ne Yapıldı:**
- Proje iskeleti (`core/`, `shaders/`, `ui/`, `exporters/`, `tests/`, `pyproject.toml`, `.gitignore`, `memory.md`) ve Python 3.12 `.venv` kuruldu.
- `core/context.py`: ModernGL offscreen EGL bağlamı ve paylaşılan tam ekran dörtgen (`fullscreen.vert`).
- `core/fbo.py`: `RenderTarget` (`RGBA32F`), `PingPongFBO`, `LayerCache` (source + composite checkpoint).
- `core/shader_loader.py`: GLSL program derleme, önbellekleme ve güvenli uniform atama.
- `core/schema.py` & `core/layer.py`: Bildirimsel `ParamSpec`/`LayerTypeSpec` şeması, 6 `BlendMode` (`Normal`, `Multiply`, `Add`, `Screen`, `Overlay`, `Height Blend`), `Layer` ve `LayerStack`.
- `core/engine.py`: `ComputeEngine` değerlendirme döngüsü ve `RenderStats` telemetrisi.
- İlk 3 temel GLSL 330 core shader'ı: `perlin_fbm.frag` (tam döşemeli Perlin/Simplex/fBM/Ridged/Billow), `voronoi.frag` (F1, F2, F2-F1, Edge Distance, Cell ID + Öklid/Manhattan/Chebyshev metrikleri), `blend.frag`.
- 26 birim testi (`tests/test_core_engine.py`) ve doğrulama PNG'leri (`phase1_perlin_fbm.png`, `phase1_voronoi_edges.png`, `phase1_composite_material.png`).

**Karşılaşılan Sorunlar ve Neden/Nasıl Çözüldü:**
1. **NVIDIA GLSL 330 Negatif `%` (Mod) Tanımsız Davranışı:** `((c.x % period) + period) % period` ifadesi negatif hücre indekslerinde Voronoi kenarlarında dikiş kırılmasına yol açtı. **Çözüm:** `floor` tabanlı `wrap_int()` fonksiyonu yazılarak toroidal `np.roll` kaydırma testleriyle matematiksel dikişsizlik doğrulandı.
2. **Çoklu EGL Bağlamı Okuma Hatası:** Aynı süreçte ikinci bir `ComputeEngine` açıldığında ilk bağlamın readback'i bozuluyordu. **Çözüm:** `GLContextManager.make_current()` ve `RenderTarget._ensure_current()` eklendi; `with ctx:` bloğu içinde `release()` çağrılmaması sağlandı.
3. **Voronoi Edge Distance Dar Dinamik Aralığı:** `min_edge` doğal olarak `~0.56` civarında tepe yapıyordu. **Çözüm:** `voronoi.frag` içinde `1.8` ölçeklemesiyle `[0, 1]` aralığında keskin taş çatlağı kontrastı elde edildi.

---

### Faz 2 — PySide6 Arayüzü ve Canlı 2D/Tiling Viewport ✅
**Ne Yapıldı:**
- `core/project.py`: Tahribatsız `.json` proje kaydetme/yükleme (`ProjectDocument`, şema sürümü ve doğrulama hataları `ProjectFileError`).
- `ui/theme.py`: Blueprint koyu tema ve teknik arka plan ızgarası (`draw_blueprint_grid`).
- `ui/layer_panel.py`: Sol Katman Yığını — ekle, sil, çoğalt, gizle/göster, sürükle-bırak ve ok tuşlarıyla sıralama, blend modu, opaklık ve Height Blend kontrastı.
- `ui/viewport.py`: Orta Viewport — tek tıkla (`1`/`2`) **2D Tekli** ve **2D 3×3 Tiling**, dikiş kılavuz çizgileri (`G`), yakınlaştırma/kaydırma (`F` / çift tık sığdır, `1:1`), imleç altında canlı `UV` ve gerçek `RGBA32F` piksel okuma HUD'u.
- `ui/inspector_panel.py`: Sağ Panel — seçili katmanın `ParamSpec` şemasından otomatik oluşan float/int slider+spinbox, enum combobox, bool checkbox, renk seçici, seed/rastgele kontrolleri + çözünürlük ve hızlı PNG export.
- `ui/main_window.py` & `main.py`: 3 panelli `QSplitter` ana pencere, `0ms` birleştirilmiş (`QTimer`) gerçek zamanlı GPU yeniden çizimi, menü/kısayollar ve durum çubuğu cache telemetrisi.
- 4 kapsamlı test (`tests/test_phase2_ui_project.py`) + ekran görüntüleri (`phase2_ui_2d_single.png`, `phase2_ui_3x3_tiling.png`).

**Karşılaşılan Sorunlar ve Neden/Nasıl Çözüldü:**
1. **`PySide6` Koleksiyon Sırası Kuralı:** `pytest` test toplama aşamasında üst düzeyde `import PySide6` yapılırsa Faz 1'in `test_core_is_independent_of_pyside6` testi başarısız olurdu. **Çözüm:** Faz 2–6 arasındaki tüm UI test dosyalarında `PySide6` ve `ui.*` importları test fonksiyonlarının içine ertelendi.
2. **Çift `render_now()` Cache Hit Yanılgısı:** `0ms` tek atımlık zamanlayıcı `processEvents()` sırasında zaten çalıştığı için testteki ekstra `render_now()` çağrısı `cache_hit_full=True` döndürüyordu. **Çözüm:** Test doğrudan canlı zamanlayıcı akışını doğrulayacak şekilde düzenlendi.

---

### Faz 3 — PBR Türetme, 3D Önizleme, Harici Görsel (+ De-Lighting) ve MKC Marka Kimliği ✅
**Ne Yapıldı:**
- **Global MKC Kimliği & `emil-design-eng`:** `ui/theme.py` ve tüm paneller MKC Space Black / Burnt Orange / Mellow White kimliğine geçirildi; başlık şeridine şeffaf `assets/mkc_logo.png` yerleştirildi.
- **PBR Türetme Boru Hattı (`core/pbr.py`):** Yükseklik/kompozit `RGBA32F` çıktısından gerçek zamanlı GPU shader'larıyla 5 PBR haritası türetildi:
  - `pbr_normal.frag`: Toroidal sarımlı 3×3 **Sobel** ve **Scharr** operatörleri, OpenGL (`+Y`) / DirectX (`-Y`) anahtarı.
  - `pbr_roughness.frag`: Baz, kontrast, min/max sıkıştırma ve ters çevirme (çukurlar mat).
  - `pbr_ao.frag`: Çok yönlü Horizon-Based Ambient Occlusion (yarıçap, güç, bias).
  - `pbr_albedo.frag`: Renkli girdiyi koruma + yükseklik tabanlı koyu/açık ton harmanlama + Metallic haritası.
- **Harici Görsel + De-Lighting + Otomatik Seamless (`image_input`):**
  - `gaussian_blur.frag` (ayrılabilir 2 geçişli yatay/dikey Gauss) + `delight.frag` (Frekans Ayrıştırması / High-Pass ile sert gölge yükseltme ve parlama bastırma) + `image_seamless.frag` (4-bölgeli ofset + yumuşak kenar harmanlama).
  - Neden ayrılabilir Gauss + clamped kenar? Dikişsizleştirme öncesinde karşı kenardaki karanlık gölgelerin diğer kenara sızmasını önlemek ve O(R²) yerine O(2R) hızda çalışmak için.
- **3D PBR Stüdyo Önizleme (`core/preview3d.py`, `ui/viewport3d.py`, `pbr_preview.vert/frag`, `studio_bg.frag`):**
  - Cook-Torrance GGX BRDF, analitik stüdyo IBL, ACES filmic ton eşleme, 4× MSAA, Küre ve Küp geometrisi, UV tekrar (`1×/2×/3×`), sol tık yörünge kamera, sağ tık / slider döndürülebilir ana ışık açısı.
  - **Önemli Performans Kararı:** 3D sahnede kamera veya ışık döndürülürken (`_on_preview3d_changed`), `_pbr_dirty=False` bırakılarak VRAM'deki hazır PBR dokuları doğrudan yeniden kullanılır; katman grafiği tekrar hesaplanmaz.
- **Sağ Panel Sekmeleri ve Kanal Çubuğu:** Inspector `Katman` | `PBR Türetme` sekmelerine ayrıldı; 2D Viewport'a `Height | Albedo | Normal | Roughness | AO | Metallic` kanal denetleme çubuğu eklendi.
- 4 test (`tests/test_phase3_pbr_3d_image.py`) + 9 doğrulama görseli (`phase3_*`).

---

### Faz 4 — Pixel Art, Grafik Tasarım Modları ve Çoklu Export (Channel Packer) ✅
**Ne Yapıldı:**
- **Filtre Katmanı Mimarisi (`LayerCategory.FILTER`):** `blend.frag`'e `u_is_filter` eklendi; filtreler üst akıştaki `ping_pong.read_texture` çıktısını `u_input` olarak alır ve ıslak/kuru RGBA karışımıyla şeffaf alfa (`alpha = 0.0`) piksellerini temiz korur.
- **Pixel Art Modu (`pixel_art.frag`):** Çözünürlük kilidi (`16×16`, `32×32`, `64×64`, `128×128`), GPU ve 2D tuvalde `Nearest-Neighbor` keskin örnekleme (`NN` düğmesi, `<=128px` otomatik), yerleşik retro paletler (Game Boy, PICO-8, CGA, Warm/Cool, Özel) ile renk niceleme (Quantization) ve sıralı **Bayer 2×2 / 4×4 / 8×8 Dithering**.
- **Grafik Tasarım / Afiş Modları:**
  - `halftone.frag`: Daire/Elmas/Çizgi desenli, açılı, CMYK/mürekkep-kağıt renkli noktalama.
  - `film_grain.frag`: Monokrom veya renkli, parlaklığa duyarlı (luminance-masked) film greni.
  - `alpha_overlay.frag`: Eşik, yumuşaklık, ters maske ve renk tonuyla şeffaf arka planlı Grunge/Overlay üretimi.
- **Channel Packer & Çoklu Format Dışa Aktarım (`exporters/` + `ui/export_dialog.py`, `Ctrl+E`):**
  - 7 hazır kanal paketleme şablonu (`exporters/packer.py`):
    1. `unreal_orm` — Unreal Engine / glTF (`_Albedo`, `_Normal`, `_ORM` [R:AO, G:Roughness, B:Metallic], `_Height`)
    2. `unity_standard` — Unity Standard / URP (`_Albedo`, `_Normal`, `_MetallicSmoothness`, `_AO`, `_Height`)
    3. `unity_hdrp` — Unity HDRP (`_BaseMap`, `_Normal`, `_MaskMap`)
    4. `pbr_separate` — Blender / Godot ayrı haritalar
    5. `graphic_overlay` — Şeffaf Afiş/Overlay RGBA
    6. `pixel_art_sprite` — Kilitli Çözünürlük Pixel Art RGBA
    7. `custom_packed` — Kullanıcının R/G/B/A kanallarını 18 kaynak arasından serbestçe seçtiği özel paketleyici (ters çevirme destekli)
  - 5 çıktı formatı (`exporters/formats.py`): **PNG 8-bit**, **PNG 16-bit (gerçek RGB/RGBA)**, **TGA (24/32-bit)**, **TIFF 8-bit**, **TIFF 16-bit (gerçek RGB/RGBA)**.
  - 2K / 4K geçici yüksek çözünürlüklü export motoru (`exporters/pipeline.py`).
- 6 test (`tests/test_phase4_styles_export.py`) + 4 doğrulama görseli (`phase4_*`).

**Karşılaşılan Sorunlar ve Neden/Nasıl Çözüldü:**
1. **Pillow 13.0 Gerçek 16-Bit RGB/RGBA Eksikliği:** Pillow 13 çok kanallı 16-bit PNG/TIFF yazmayı desteklemiyor ve `Image.fromarray(u16, mode="I;16")` hata veriyor. **Çözüm:** Tek kanalda `Image.frombuffer("I;16", ...)`, çok kanallı 16-bit PNG ve TIFF için ise saf Python `struct` + `zlib` kullanan standart uyumlu gerçek 16-bit RGB/RGBA kodlayıcıları yazıldı.
2. **PySide6 `(str, Enum)` `QComboBox` Unboxing Hatası:** `QComboBox.currentData()` `str` alt sınıfı Enum'ları düz `str` olarak geri döndürüyordu. **Çözüm:** `.value` saklanıp okurken `ExportFormat(...)` / `ChannelSource(...)` ile yeniden sarıldı.
3. **Arayüz Görsel Denetimiyle Yakalanan Cila Hataları:** `TextureViewport`'ta `nearest_btn` bağlantısının `self.canvas` oluşturulmadan önce yapılması, `ExportDialog` satırlarında `QFrame` stil sızıntısı (`QFrame#mapRow` ile sınırlandı), araç çubuğu daralması (`Dikiş`, `NN` kısaltmaları) ve durum çubuğu sağ kesilmesi (`setSizeGripEnabled(False)` + `setMinimumWidth(340)`) düzeltildi.

---

### Faz 5 — İş Akışı Hızlandırıcıları, SVG ve Palet Sistemi ✅
**Ne Yapıldı:**
- **Preset (Şablon) Kütüphanesi (`core/presets.py`, `ui/preset_panel.py`, `ui/layer_panel.py`):**
  - Sol panele `Katmanlar` | `Şablonlar` sekmeleri eklendi.
  - 6 hazır GPU küçük önizlemeli şablon: `Paslı Metal` (3D PBR, 512), `64×64 Piksel Çimen` (Pixel Art, 64), `Yıpranmış Afiş Kağıdı` (Afiş/2D, 1024), `Kırık Bazalt Kaya` (3D PBR, 512), `MKC Halftone Afiş` (Afiş/2D, 512), `Şeffaf Grunge Overlay` (Afiş/2D, 512).
  - Kullanıcının mevcut katman grafiğini `~/.config/mkc-material-lab/presets/` altına tahribatsız `.json` şablon olarak kaydetme ve silme.
- **Batch Seed — Toplu Varyasyon (`exporters/batch.py`, `ui/batch_dialog.py`, `Ctrl+B`):**
  - Aynı katman grafiğinin yalnızca `Seed` değerlerini kaydırarak tek tıkla 1–200 arası benzersiz varyasyonu seçili format/kanal paketine göre (düz veya alt klasörlerle) dışa aktarma; tek geçici GPU bağlamıyla yüksek hız.
- **Lospec Palet İçe Aktarma & Color Ramp (`core/palette.py`, `shaders/color_ramp.frag`):**
  - `.hex`, GIMP `.gpl`, JASC `.pal` ve ikili Microsoft RIFF `.pal` formatlarını ayrıştıran okuyucu.
  - 1D `N×1 RGBA32F` GPU LUT dokusu (`texelFetch`) hem `color_ramp.frag` (Smooth/Stepped gradyan haritası) hem `pixel_art.frag` (özel paletli quantization + Bayer dithering) tarafından paylaşılır.
  - Ana pencereye `.hex`/`.gpl`/`.pal` sürükle-bırak desteği.
- **SVG / Maske Katmanı (`core/svg_loader.py`, `shaders/svg_mask.frag`):**
  - 3 kademeli UI-bağımsız rasterizasyon: GUI açılışında kayıt edilen süreç içi `QtSvg.QSvgRenderer` → `rsvg-convert` → saf Python XML/Pillow yedek.
  - Separable `gaussian_blur.frag` üzerinden yumuşak bevel eğimi hesaplayarak 3 mod üretir: **Keskin Maske**, **Kabartmalı Rozet (Height/Normal/3D)** ve prosedürel kenar dökülmeli **Aşınmış Decal**.
- 5 test (`tests/test_phase5_presets_batch_svg_palette.py`) + 4 doğrulama görseli (`phase5_*`).

**Karşılaşılan Sorunlar ve Neden/Nasıl Çözüldü:**
1. **Çok Parametreli Inspector'da Widget Sıkışması & Hayalet Widget:** 14 parametreli `svg_mask`/`image_input` katmanları açıldığında `QScrollArea` içindeki kontroller üst üste biniyor, katman değiştirildiğinde eski widget'lar kısa süre ekranda kalıyordu. **Çözüm:** Tüm parametre kontrollerine sabit dikey `QSizePolicy.Fixed` + `setMinimumHeight`, layout'a `QLayout.SizeConstraint.SetMinimumSize`, temizlemede `widget.hide(); widget.setParent(None); widget.deleteLater()` uygulandı.
2. **SVG Aşınma Eğrisi:** `wear_amount = 0.55` değerinde kenar dökülmesi fazla yumuşaktı. **Çözüm:** `svg_mask.frag` içindeki `wear_thresh` eğrisi belirgin boya/kenar dökülmesi verecek şekilde yeniden kalibre edildi.
3. **Şablon Kategori Haplarının Kesilmesi:** Tek satırlı `QHBoxLayout` 285px sol panelde kategori düğmelerini kesiyordu. **Çözüm:** 2 satırlı `QGridLayout`'a geçildi.

---

### Faz 6 — Flipbook Animasyon, Özel 3D Model ve Özel GLSL Eklentisi ✅
**Ne Yapıldı:**
- **Kusursuz `u_time` Döngü & Flipbook (`exporters/flipbook.py`, `ui/flipbook_dialog.py`, `ui/viewport.py`):**
  - `perlin_fbm.frag` ve `voronoi.frag` tam sayı döngü fazı (`2π · round(anim_speed) · u_time`) ile `t=0.0` ve `t=1.0` karelerinin matematiksel olarak birebir örtüşmesini garanti eder.
  - `ComputeEngine.evaluate(..., time=...)` zamana duyarlı katmanları seçici olarak kirletir; statik taban katmanları önbellekten okunur.
  - Viewport altı oynatıcı çubuğu (`▶ Oynat / ❚❚ Duraklat`, `u_time` scrubber, 8–60 FPS, `Flipbook...`) + `FlipbookDialog` (`Ctrl+Shift+F`, 2×2 / 4×4 / 6×6 / 8×8 / Özel Izgara Sprite Sheet veya Sıralı Kareler, tüm PBR kanalları ve formatlar).
- **Özel 3D Model Önizleme (`core/mesh_loader.py`, `core/preview3d.py`, `ui/viewport3d.py`):**
  - Saf Python + NumPy `.OBJ` (negatif indeksler, `v/vt/vn`, dörtgen/n-gon fan üçgenleme) ve ikili glTF 2.0 `.GLB` (JSON+BIN chunk, strided bufferView, düğüm hiyerarşisi matris/TRS kuaterniyon dönüşümleri, V-ekseni OpenGL düzeltmesi, UV yoksa küresel yedek, pürüzsüz alan-ağırlıklı normal ve Gram-Schmidt teğet hesabı) yükleyicisi.
  - 3D viewport'a `Özel` model düğmesi, `+ .OBJ/.GLB` seçici, sürükle-bırak kabulü ve üçgen sayılı HUD eklendi.
- **Özel GLSL `.frag` Shader Katmanı (`core/custom_glsl.py`, `shaders/examples/custom_plasma_loop.frag`, `ui/inspector_panel.py`):**
  - Harici `.frag` dosyalarını uygulamayı yeniden derlemeden yükleme (sürükle-bırak veya dosya seçici); disk değişikliği kontrolü ve canlı `Derle` yenileme.
  - `parse_glsl_uniforms()`: `u_resolution`, `u_time`, `u_seed`, `u_input` yerleşiklerini ayırır; diğer `float`, `int`, `bool`, `vec3` (renk) uniform'ları için satır içi `// min=... max=... default=... step=...` ipuçlarıyla dinamik Inspector kontrolleri üretir; değerleri `Layer.custom_uniforms` altında `.json` projeye kaydeder.
  - `uniform sampler2D u_input;` bildiren özel shader'lar otomatik olarak üst katman dokusunu alır ve `u_is_filter=1` alfa korumalı filtre olarak harmanlanır.
  - Derleme hatası oluştuğunda uygulama çökmez; koyu kırmızı tanılama dokusu çizilir ve GLSL hata mesajı `DERLEME LOGU` konsolunda gösterilir.
- 5 test (`tests/test_phase6_flipbook_mesh_glsl.py`) + 5 doğrulama görseli (`phase6_*`).

**Karşılaşılan Sorunlar ve Neden/Nasıl Çözüldü:**
1. **GLSL Bağlayıcısının `in_uv`'yi Optimize Edip Kaldırması (`KeyError: 'in_uv'`):** `v_uv` kullanmayan sade özel `.frag` shader'larda (örn. düz renk veya `gl_FragCoord` tabanlı shader) OpenGL bağlayıcısı `fullscreen.vert`'teki `in_uv` özniteliğini sildiği için ModernGL VAO oluştururken hata veriyordu. **Çözüm:** `GLContextManager.create_fullscreen_vao()`, `"in_uv" in program` kontrolü yaparak `in_uv` yoksa `"2f 2x4"` (2 float pozisyon + 8 byte atlama) formatıyla 16-byte VBO adımını koruyarak bağlanır.
2. **Inspector `GLSL SHADER` Kartının Yatay Taşması:** Görsel denetimde `GLSL UNİFORM & DERLEME` + `BAŞARILI` + `Yeniden Derle` satırının 310px panelden taşarak sağdaki `Rastgele`, `Sıfırla`, `Seç...` ve renk kutularını kırptığı görüldü. **Çözüm:** Başlık `GLSL SHADER`, düğme `Derle` olarak sadeleştirildi ve `_PathParamControl` içindeki `QLineEdit`'e `setMinimumWidth(0)` verildi; sonraki ekran görüntüsünde sıfır taşma doğrulandı.
3. **Özel 3D Modellerde Sarım Yönü / Açık Kabuk Güvenliği:** Test torus `.OBJ` modelinde içe bakan yüz sarımı görsel denetimde hemen fark edildi; gerçek kullanıcı modellerinde de açık yüzeyler veya aynalanmış glTF düğümleri olabileceği için `PBRPreviewRenderer` `PreviewMesh.CUSTOM` modunda `CULL_FACE`'i devre dışı bırakacak ve `pbr_preview.frag` içinde `!gl_FrontFacing` için normali ters çevirecek şekilde güncellendi; ayrıca test torus sarımı dışa bakan CCW olarak düzeltildi.

---

## 5. Tam Dosya Envanteri (60 Dosya)

### Giriş Noktası, Yapılandırma ve Varlıklar
- `main.py` — Uygulama başlatıcı (`apply_blueprint_theme` + `MainWindow`)
- `pyproject.toml` — Paket ve pytest yapılandırması
- `assets/mkc_logo.png` — MKC şeffaf Burnt Orange M-Mark logosu
- `memory.md` — Bu proje hafızası ve mühendislik raporu

### Çekirdek GPU Motoru (`core/` — 15 dosya, sıfır PySide6 bağımlılığı)
- `core/__init__.py` — Genel API dışa aktarımları
- `core/context.py` — ModernGL EGL offscreen bağlamı + esnek fullscreen VAO
- `core/fbo.py` — `RGBA32F` `RenderTarget`, `PingPongFBO`, `LayerCache`
- `core/shader_loader.py` — GLSL 330 program derleyici/önbelleği
- `core/schema.py` — 10 kayıtlı katman şeması (5 Üreteç: `perlin_fbm`, `voronoi`, `image_input`, `svg_mask`, `custom_glsl`; 5 Filtre: `pixel_art`, `halftone`, `film_grain`, `alpha_overlay`, `color_ramp`)
- `core/layer.py` — `Layer`, `LayerStack`, kirli bayraklar ve `custom_uniforms`
- `core/engine.py` — `ComputeEngine` (Ping-Pong, Dirty Flag, De-Lighting, LUT, SVG bevel, `u_time`, özel GLSL, PBR)
- `core/project.py` — Tahribatsız `.json` proje okuma/yazma ve doğrulama
- `core/pbr.py` — `PBRSettings`, `PBRChannel`, `PBRMapSet`, `PBRPipeline`
- `core/preview3d.py` — Cook-Torrance GGX 3D Küre/Küp/Özel Model PBR görüntüleyici
- `core/palette.py` — Lospec `.hex`/`.gpl`/JASC+RIFF `.pal` ayrıştırıcı ve yerleşik rampalar
- `core/svg_loader.py` — 3 kademeli SVG rasterizasyon katmanı
- `core/presets.py` — 6 yerleşik + kullanıcı `.json` şablon yönetimi ve GPU önizleme üretici
- `core/mesh_loader.py` — Saf Python + NumPy `.OBJ` ve `.GLB` 3D model yükleyicisi
- `core/custom_glsl.py` — `.frag` uniform tarayıcı ve `CustomShaderStatus`

### Dışa Aktarım Motoru (`exporters/` — 6 dosya, sıfır PySide6 bağımlılığı)
- `exporters/__init__.py`
- `exporters/packer.py` — 7 kanal paketleme şablonu ve 18 kaynaklı `ChannelSlot`
- `exporters/formats.py` — 8/16-bit PNG (stdlib gerçek 16-bit RGB/RGBA), TGA, 8/16-bit TIFF yazıcıları
- `exporters/pipeline.py` — Çoklu harita / yüksek çözünürlüklü export boru hattı
- `exporters/batch.py` — Toplu Seed varyasyon dışa aktarıcısı
- `exporters/flipbook.py` — `u_time` Sprite Sheet ve Sıralı Kare dışa aktarıcısı

### GLSL 330 Core Shader'lar (`shaders/` — 21 dosya)
- **Vertex (2):** `fullscreen.vert`, `pbr_preview.vert`
- **Üreteç & Karıştırma (4):** `perlin_fbm.frag`, `voronoi.frag`, `blend.frag`, `svg_mask.frag`
- **Harici Görsel & De-Lighting (3):** `gaussian_blur.frag`, `delight.frag`, `image_seamless.frag`
- **PBR & 3D Stüdyo (6):** `pbr_normal.frag`, `pbr_roughness.frag`, `pbr_ao.frag`, `pbr_albedo.frag`, `pbr_preview.frag`, `studio_bg.frag`
- **Stil & Grafik Filtreleri (5):** `pixel_art.frag`, `halftone.frag`, `film_grain.frag`, `alpha_overlay.frag`, `color_ramp.frag`
- **Örnek Özel GLSL (1):** `shaders/examples/custom_plasma_loop.frag`

### PySide6 Masaüstü Arayüzü (`ui/` — 10 dosya)
- `ui/__init__.py`, `ui/theme.py` (MKC kimliği & Emil Craft stili)
- `ui/main_window.py` (Ana pencere, menüler, kısayollar, sürükle-bırak, animasyon zamanlayıcısı)
- `ui/layer_panel.py` (Katmanlar & Şablonlar sol paneli)
- `ui/preset_panel.py` (GPU önizlemeli şablon kütüphanesi)
- `ui/viewport.py` (2D Tekli, 3×3 Tiling, PBR kanal çubuğu ve `u_time` oynatıcı)
- `ui/viewport3d.py` (3D PBR Küre/Küp/Özel `.OBJ`/`.GLB` sahnesi ve ışık açısı kontrolü)
- `ui/inspector_panel.py` (Dinamik katman denetçisi, özel GLSL kartı ve PBR türetme sekmesi)
- `ui/export_dialog.py`, `ui/batch_dialog.py`, `ui/flipbook_dialog.py`

### Otomatik Testler (`tests/` — 6 dosya, 50 test)
- `tests/test_core_engine.py` — 26 test (Faz 1: PySide6 bağımsızlığı, RGBA32F hassasiyet, Perlin/Voronoi dikişsizlik, 6 blend matematiği, Dirty Flag cache)
- `tests/test_phase2_ui_project.py` — 4 test (Faz 2: JSON round-trip/hata doğrulama, canlı UI 2D & 3×3 Tiling)
- `tests/test_phase3_pbr_3d_image.py` — 4 test (Faz 3: Normal/Roughness/AO, De-Lighting+Seamless, 3D Küre/Küp + ışık döndürme, MKC UI)
- `tests/test_phase4_styles_export.py` — 6 test (Faz 4: Exporter PySide6 bağımsızlığı, Pixel Art + Bayer, Halftone/Grain/Alpha, PNG8/16+TGA+TIFF8/16, Channel Packer 7 şablon, ExportDialog UI)
- `tests/test_phase5_presets_batch_svg_palette.py` — 5 test (Faz 5: Lospec `.hex/.gpl/.pal`, GPU Color Ramp & Pixel Art LUT, SVG Embossed Badge & Worn Decal, Preset CRUD, Batch Seed, sürükle-bırak UI)
- `tests/test_phase6_flipbook_mesh_glsl.py` — 5 test (Faz 6: `u_time` tam döngü & statik cache koruması, Sprite Sheet & Normal sekans flipbook, `.OBJ` & `.GLB` 3D yükleme/render, özel `.frag` uniform algılama + JSON + `u_input` + hata kurtarma, tam UI)

---

## 6. Doğrulama Özeti ve Çalıştırma

- **Test Komutu:** `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v`
- **Son Sonuç:** **`50 passed in 7.30s`** (0 hata, 0 uyarı)
- **Görsel Doğrulama Arşivi (`tests/output/` — 27 PNG):** Faz 1'den Faz 6'ya kadar tüm renderlar, 3D önizlemeler, diyaloglar ve ana pencere durumları üretilip tek tek görsel olarak denetlenmiştir.
- **Uygulamayı Başlatma:**
  ```bash
  .venv/bin/python main.py
  ```
