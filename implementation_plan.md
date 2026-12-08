# Implementation Plan — Huss-Huss & Interactive 3D Hologram Computer Vision App

Dokumen ini merinci rencana arsitektur, desain algoritma, struktur file, dan tahapan implementasi aplikasi Computer Vision real-time berbasis webcam dengan dua fitur utama:
1. **Deteksi Gerakan Menyilang ("Huss" Gesture)** — tangan kanan menyilang ke kiri atau tangan kiri menyilang ke kanan memicu sound effect *"Huss"* (1 bunyi dari `huss.mp3` detik ke-2) beserta subtitle dinamis dengan efek highlight mencolok.
2. **Objek 3D Hologram Interaktif dengan Transisi Smooth** — menggerakkan kedua tangan menampilkan **Kubus/Rectangle 3D** dengan kedua sisinya menempel langsung pada kedua tangan, dan melakukan **Pinch** mengubahnya secara halus (morphing dua arah) menjadi **Lingkaran/Bola 3D** bergaya wireframe neon.

---

## 1. Analisis Lingkungan & Aset Eksisting

Berdasarkan inspeksi workspace `D:\Work\huss-huss_computer-vision` dan interpreter `C:\laragon\bin\python\python-3.10\python.exe` (Python 3.10.6):

| Komponen | Status Saat Ini | Catatan Teknis |
|---|---|---|
| **OpenCV** | `opencv-python 5.0.0` (Win32 UI: YES) | Siap pakai untuk capture webcam, proyeksi/rendering 2D-3D, bloom glow, dan window GUI. |
| **MediaPipe** | `mediapipe 1.2.0` | **Penting:** `mp.solutions` sudah dihapus di MediaPipe 1.2.0. Aplikasi akan memakai **MediaPipe Tasks API** (`mediapipe.tasks.python.vision.HandLandmarker` & `PoseLandmarker`, `RunningMode.VIDEO`). |
| **NumPy & SciPy** | `numpy 1.26.4`, `scipy 1.15.2` | Untuk transformasi 3D vectorized, smoothing filter, dan baca/tulis file WAV (`scipy.io.wavfile`). |
| **Audio Playback** | `sounddevice 0.5.6` (19 audio devices terdeteksi) | Dipakai untuk playback SFX non-blocking berlatensi rendah via persistent `OutputStream`. |
| **Decoder MP3** | `PySide6 6.10.1` (`QtMultimedia.QAudioDecoder` + built-in FFmpeg 7.1.2) | Tidak ada `ffmpeg` di PATH, namun `PySide6` sudah menyertakan FFmpeg 7.1.2 internal. Digunakan **hanya sekali** pada script setup untuk mengekstrak `huss.mp3` menjadi `assets/huss_sfx.wav`. |
| **Tipografi Subtitle** | `Pillow 12.1.0` | Untuk render teks subtitle bold yang tajam dengan outline & efek highlight neon (jauh lebih rapi dibanding `cv2.putText`). |
| **Source Audio** | `huss.mp3` (durasi 75.34s, 44.1 kHz stereo) | Hasil analisis envelope RMS per 10ms di sekitar detik ke-2 menemukan 3 bunyi *"HUS"* beruntun: **HUS #1 (`2.25s–2.48s`)**, **HUS #2 (`2.48s–2.66s`)**, **HUS #3 (`2.67s–2.86s`)**. Default mengambil **1 bunyi HUS #1 (`2.25s–2.48s`, ~230ms)**. |

> **Keunggulan:** Tidak memerlukan instalasi `pip` tambahan — seluruh library yang dibutuhkan sudah tersedia di `C:\laragon\bin\python\python-3.10`. Hanya perlu mengunduh 2 file model resmi MediaPipe (`.task`) ke folder `models/`.

---

## 2. Arsitektur Sistem & Alur Pipeline

```mermaid
flowchart LR
    CAM["Webcam (Mirrored Frame)"] --> TRK["Tracker (HandLandmarker + PoseLandmarker)"]
    TRK --> HUSS["HussGestureDetector (Cross-Body Swipe)"]
    TRK --> G3D["Holo3DStateController (2-Hand & Pinch Morph)"]
    HUSS -->|"Trigger Event"| SFX["AudioEngine (Polyphonic sounddevice)"]
    HUSS -->|"Trigger Event + Trail"| SUB["SubtitleFXRenderer (Bold Highlight + Slash)"]
    G3D -->|"Pose, Anchors, Morph alpha"| HOLO["Holo3DRenderer (Spherified Cube <-> Sphere + Bloom)"]
    TRK --> HUD["HUDOverlay (Hand Skeleton + Mode Badge)"]
    HOLO --> COMP["Frame Compositor (OpenCV Window)"]
    SUB --> COMP
    HUD --> COMP
```

### Struktur File Proyek

```text
D:\Work\huss-huss_computer-vision\
├── main.py                      # Entry point: main webcam loop, integrasi modul, hotkey kontrol
├── config.py                    # Semua parameter tunable (threshold, warna, timestamp SFX, smoothing)
├── implementation_plan.md       # Dokumen rencana implementasi ini
├── huss.mp3                     # File audio sumber asli (tidak dimodifikasi)
├── assets/
│   └── huss_sfx.wav             # Hasil ekstraksi otomatis 1 bunyi "Huss" (2.25s - 2.48s)
├── models/
│   ├── hand_landmarker.task     # Model resmi MediaPipe HandLandmarker (21 landmark x 2 tangan)
│   └── pose_landmarker_lite.task# Model resmi MediaPipe PoseLandmarker Lite (midline bahu + fallback blur)
├── scripts/
│   └── setup_assets.py          # Script setup satu kali: download model .task + ekstrak assets/huss_sfx.wav
└── src/
    ├── __init__.py
    ├── tracker.py               # Wrapper MediaPipe 1.2 Tasks + verifikasi handedness + One-Euro smoothing
    ├── gesture_huss.py          # Detektor gerakan tangan kanan->kiri & kiri->kanan + cooldown/re-arm
    ├── gesture_3d.py            # Detektor 2 tangan & pinch (hysteresis) + interpolator morph 0.0 <-> 1.0
    ├── holo_renderer.py         # Mesh Spherified-Cube <-> Sphere, proyeksi 3D, neon glow bloom
    ├── subtitle_fx.py           # Render subtitle "HUSS!" dengan efek highlight mencolok & swipe slash
    ├── audio_engine.py          # Mixer polyphonic latensi rendah berbasis sounddevice.OutputStream
    └── hud_overlay.py           # Overlay skeleton tangan (cyan/hijau + ujung jari merah) & status badge
```

---

## 3. Desain Teknis Detail Per Modul

### 3.1 Setup Aset & Model (`scripts/setup_assets.py`)
1. **Download Model MediaPipe Tasks** (jika belum ada di `models/`):
   - `models/hand_landmarker.task` dari:
     `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`
   - `models/pose_landmarker_lite.task` dari:
     `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task`
2. **Ekstraksi 1 Sound Effect "Huss" (`assets/huss_sfx.wav`)**:
   - Mendekode `huss.mp3` menggunakan `PySide6.QtMultimedia.QAudioDecoder` (44.1 kHz, 16-bit PCM).
   - Memotong rentang `SFX_START_SEC = 2.25` hingga `SFX_END_SEC = 2.48` (~230ms, 1 bunyi *"HUS"* bersih tanpa bocor ke narasi maupun ke bunyi ke-2).
   - Menerapkan fade-in `5 ms` dan fade-out `15 ms` agar tidak ada suara *click/pop*, normalisasi puncak ke `-1 dBFS`, lalu menyimpannya ke `assets/huss_sfx.wav`.
   - `main.py` otomatis memanggil pengecekan aset/model di awal jika file belum tersedia.

---

### 3.2 Hand & Pose Tracking (`src/tracker.py`)
- Webcam dibalik horizontal (`cv2.flip(frame, 1)`) agar tampilan natural seperti cermin.
- Menggunakan dua landmarker pada `RunningMode.VIDEO` dengan `timestamp_ms` monoton naik:
  - **`HandLandmarker` (`num_hands=2`)**: mengekstrak 21 landmark 3D per tangan + label `Left`/`Right`.
  - **`PoseLandmarker` (`pose_landmarker_lite.task`, `num_poses=1`)**: menyediakan titik bahu kiri (`#11`), bahu kanan (`#12`), dan pergelangan tangan (`#15`, `#16`).
- **Mengapa menyertakan `PoseLandmarker` ringan?**
  1. **Garis tengah tubuh dinamis (`torso_mid_x`) & skala bahu (`shoulder_width`)**: deteksi gerakan menyilang tetap akurat meskipun user duduk agak ke kiri/kanan layar atau dekat/jauh dari kamera (tidak bergantung pada garis mati `x = 0.5`).
  2. **Tahan motion-blur saat swipe cepat**: saat tangan digerakkan cepat (*"HUS HUS HUS"* seperti gambar referensi), `HandLandmarker` terkadang kehilangan 1–2 frame akibat blur, sementara `PoseLandmarker` tetap melacak pergelangan tangan dengan stabil sebagai fallback posisi swipe.
- **Landmark Smoothing (One-Euro Filter)**: meredam getaran mikro (*jitter*) saat tangan diam, tetapi tetap responsif tanpa lag saat tangan bergerak cepat.
- **Pemetaan Handedness yang Konsisten**: memastikan label tangan kiri/kanan pada gambar mirror dipetakan secara konsisten ke tangan anatomis user (tervalidasi juga terhadap posisi bahu/pergelangan dari PoseLandmarker).

---

### 3.3 Deteksi Gerakan Menyilang "Huss" (`src/gesture_huss.py`)
Mendeteksi dua pola gerakan sesuai gambar referensi:
- **Tangan Kanan menyilang ke Kiri** (di layar mirror: bergerak dari kanan ke kiri melewati garis tengah dada).
- **Tangan Kiri menyilang ke Kanan** (di layar mirror: bergerak dari kiri ke kanan melewati garis tengah dada).

**Algoritma State Machine per Tangan (`ARMED` $\to$ `TRIGGERED` $\to$ `COOLDOWN`)**:
1. Menyimpan *rolling history* posisi pusat telapak / pergelangan `(x, y, t)` selama ~0.35 detik terakhir.
2. Menghitung posisi relatif ternormalisasi terhadap bahu:
   - `rel_x = (hand_x - torso_mid_x) / shoulder_width`
   - Kecepatan horizontal `vel_x` (satuan `shoulder_width / detik`) dan perpindahan bersih `disp_x`.
3. **Syarat Trigger Tangan Kanan $\to$ Kiri**:
   - Dalam window 0.35s terakhir, tangan sempat berada di sisi asalnya (`rel_x > -0.10`).
   - Posisi saat ini melewati garis tengah ke sisi kiri (`rel_x < -0.18`).
   - Kecepatan menyilang ke kiri memenuhi ambang (`vel_x < -1.1`) dan perpindahan bersih cukup tegas (`disp_x < -0.35`).
   - Posisi vertikal berada di area dada/bahu/wajah (bukan di pangkuan).
4. **Syarat Trigger Tangan Kiri $\to$ Kanan** (simetris):
   - Sempat di `rel_x < +0.10`, melintas ke `rel_x > +0.18`, `vel_x > +1.1`, `disp_x > +0.35`.
5. **Anti Double-Trigger & Mendukung Gerakan Cepat Beruntun**:
   - Cooldown per tangan `0.22 detik` (pas dengan tempo gerakan *"HUS HUS HUS"*).
   - Tangan yang sama baru kembali `ARMED` setelah mundur mendekati sisi asalnya (`|rel_x| < 0.05` atau kembali ke sisi asal), sementara tangan satunya tetap bebas langsung memicu (memungkinkan gerakan kiri-kanan-kiri bergantian dengan cepat!).
6. **Anti-Konflik dengan Mode 3D Dua Tangan**:
   - Pada mode Kubus 3D dua tangan, tangan kiri berada di sisi kiri dan tangan kanan di sisi kanan (tidak menyilang melewati midline dengan kecepatan tinggi), sehingga gerakan membesarkan/memutar kubus 3D tidak akan memicu *"Huss"* secara tidak sengaja.

---

### 3.4 Low-Latency Polyphonic Audio Engine (`src/audio_engine.py`)
- Memuat `assets/huss_sfx.wav` ke array NumPy `float32` di RAM saat startup.
- Membuka satu persistent `sounddevice.OutputStream` dengan callback mixer software ringan (mendukung hingga 6 *voice* tumpang-tindih).
- **Keuntungan dibanding `sd.play()`**:
  - Latensi trigger sangat rendah (< 15ms) dan **non-blocking** (FPS webcam tidak pernah tersendat).
  - Gerakan beruntun cepat (*"HUS! HUS! HUS!"*) terdengar mulus tanpa bunyi sebelumnya terpotong kasar (*hard cut*).

---

### 3.5 Subtitle Dinamis & Efek Highlight Mencolok (`src/subtitle_fx.py`)
- Dirender memakai `Pillow` (font sistem bold seperti `Impact` / `Arial Bold` / `Segoe UI Bold`) lalu di-blend halus ke frame OpenCV.
- **Tampilan & Efek Highlight Mencolok**:
  - **Mode Combo Dinamis**: gerakan pertama menampilkan `HUSS!`; jika gerakan berikutnya terjadi dalam jeda `1.1 detik`, teks bertambah menjadi `HUSS HUSS!` lalu `HUSS HUSS HUSS!` (maksimal 3 kata atau reset rapi), dengan **kata terbaru mendapatkan efek highlight paling terang**.
  - **Neon Highlight Pill & Glow**: latar belakang sorotan menyala (kuning elektrik `#FFE600` / gradien neon) dengan efek Gaussian bloom di belakang kata aktif + outline gelap tebal + drop shadow agar sangat mencolok di kondisi pencahayaan apa pun.
  - **Elastic Pop-In Animation**: saat terpicu, teks membesar cepat dengan *overshoot* (`0.6x -> 1.25x -> 1.0x` dalam ~120ms), bertahan ~450ms, lalu fade-out lembut ~250ms.
  - **Directional Swipe Slash FX**: kilatan garis energi neon singkat (~200ms) mengikuti lintasan ayunan tangan saat menyilang.

---

### 3.6 Deteksi Dua Tangan, Pinch & State Transisi Smooth (`src/gesture_3d.py`)
Mengatur siklus hidup objek 3D dan transisi dua arah **Kubus 3D $\leftrightarrow$ Bola 3D**:

1. **Deteksi Pinch Tahan Jarak (Scale-Invariant + Hysteresis)**:
   - Menghitung rasio jarak ujung ibu jari (`#4`) ke ujung telunjuk (`#8`) dibagi ukuran telapak (`wrist #0` ke `middle_mcp #9`):
     $$\text{pinch\_ratio} = \frac{\|\mathbf{p}_4 - \mathbf{p}_8\|}{\|\mathbf{p}_0 - \mathbf{p}_9\|}$$
   - **Schmitt Trigger (Hysteresis)** untuk mencegah kedip:
     - Masuk status pinch jika `pinch_ratio < 0.34` (stabil minimal 3 frame).
     - Keluar status pinch jika `pinch_ratio > 0.44` (stabil minimal 3 frame).
2. **Aturan Mode Target & Transisi Dua Arah**:
   - **Summon Awal Kubus (Merapatkan Kedua Telapak Tangan)**:
     - Saat kedua tangan terbuka tanpa sebelumnya memiliki objek aktif, Kubus 3D **tidak langsung muncul** sampai kedua telapak tangan dirapatkan berdekatan (`d_px < PALMS_TOGETHER_RATIO * avg_palm` atau `< PALMS_TOGETHER_FRAME_FRAC * frame_width`) selama ~70ms (`PALMS_TOGETHER_HOLD_SEC`), yang men-charge dan membuka kunci (`_cube_unlocked = True`).
     - Setelah terbuka dan kedua telapak tangan dilepas perlahan menjauh, ukuran kubus langsung membesar mulus mengikuti jarak kedua telapak tangan dengan sisi kiri ($\mathbf{A}_L$) dan sisi kanan ($\mathbf{A}_R$) terus menempel responsif pada masing-masing telapak tangan (termasuk saat satu tangan digerakkan naik/turun).
   - **Kondisi 2 Tangan Aktif, Tanpa Pinch** (`_cube_unlocked = True` atau sedang transisi turun dari Bola 3D aktif):
     - Target `morph = 0.0` (**Kubus / Rectangle 3D**), sisi kiri menempel presisi di jangkar Tangan Kiri ($\mathbf{A}_L$) dan sisi kanan menempel presisi di jangkar Tangan Kanan ($\mathbf{A}_R$).
     - Jika sebelumnya sedang berada di mode Bola 3D (`_visibility > 0.25` dan `_morph_alpha > 0.25`) lalu user melepas pinch dengan 2 tangan terlihat, `_cube_unlocked` otomatis aktif agar **Bola 3D $\to$ Kubus 3D** ber-morph secara mulus.
   - **Kondisi Pinch Aktif** (baik ketika 2 tangan sedang aktif lalu user pinch, **maupun** ketika user langsung pinch 1 atau 2 tangan):
     - Target `morph = 1.0` (**Lingkaran / Bola 3D**).
     - Jika 2 tangan terlihat: pusat bola berada di titik tengah kedua tangan dan radiusnya mengikuti rentang kedua tangan (persis gaya gambar referensi ke-3).
     - Jika hanya 1 tangan pinch: bola tampil di sekitar titik pinch tangan tersebut; begitu tangan kedua diangkat dan pinch dilepas, posisi pusat & skala meluncur mulus (*smooth lerp*) ke titik tengah kedua tangan sambil ber-morph menjadi Kubus 3D.
   - **Reset ke Idle**: jika tangan diturunkan melewati masa *grace period* (`300ms`) dan visibilitas turun ke nol, status `_cube_unlocked` direset ke `False` sehingga perlu merapatkan kedua telapak tangan lagi untuk memunculkan Kubus 3D baru.
3. **Interpolasi Smooth Frame-Rate Independent & Basis 3D Presisi**:
   - Menghitung proyeksi perspektif balik (*inverse-perspective*) untuk kedua telapak tangan menjadi jangkar dunia 3D $\mathbf{P}_L, \mathbf{P}_R$, lalu membangun basis ortonormal $\mathbf{R}_{\text{cube}}$ dengan sumbu X sejajar $\mathbf{P}_R - \mathbf{P}_L$ dan kemiringan pandang konstan `CUBE_VIEW_TILT_DEG = 20°` agar sisi kiri/kanan menempel tepat di telapak tangan tanpa lag saat salah satu tangan naik/turun.
   - Semua parameter transisi dihaluskan dengan eksponensial berbasis `dt`:
     $$v \leftarrow v + (v_{\text{target}} - v)\cdot\left(1 - e^{-k \cdot \Delta t}\right)$$
   - Parameter yang diinterpolasi mulus:
     - `morph_alpha` $\in [0.0, 1.0]$ (durasi efektif ~0.35–0.45 detik, lalu di-mapping melalui kurva *smoothstep* $e = 3\alpha^2 - 2\alpha^3$).
     - `visibility` $\in [0.0, 1.0]$ (fade-in/scale-in saat tangan muncul, ditambah **grace period 300ms** sebelum fade-out agar tidak berkedip bila tracking terputus sesaat).
     - `center_3d`, `half_extents`, `sphere_radius`, `rotation_mat` (via Quaternion SLERP), dan `color_rgb`.
     - Pada mode Kubus 3D terkunci (`e < 0.02`), posisi dan rotasi langsung mengunci ke jangkar telapak yang sudah di-filter *One-Euro* agar responsivitas nol-lag saat menggerakkan satu tangan ke atas/bawah, sedangkan saat morph Kubus $\leftrightarrow$ Bola digunakan kekakuan adaptif agar transisi sangat halus.
   - **Supresi saat Huss Swipe**: selama tangan sedang menyilang melewati midline pada aksi *"Huss"*, target kubus 2 tangan ditahan sementara agar tidak muncul kubus yang terlipat/gepeng.

---

### 3.7 Renderer 3D Hologram: Spherified-Cube $\leftrightarrow$ Sphere (`src/holo_renderer.py`)
Agar transisi antara **Kubus/Rectangle 3D** dan **Lingkaran/Bola 3D** benar-benar mulus tanpa *popping* atau perubahan jumlah garis, keduanya dibangun dari **satu topologi mesh terpadu (Spherified Cube)**:

1. **Topologi Mesh Terpadu**:
   - 6 sisi kubus, masing-masing disubdivisi menjadi grid $10 \times 10$ (wireframe rapi dan tetap cepat 30–60 FPS di CPU dengan NumPy vectorized).
   - **Bentuk Kubus/Rectangle 3D ($\alpha = 0$)**:
     - Koordinat lokal $(u, v, w) \in [-1, 1]^3$ diskalakan menjadi setengah-lebar $h_x = \frac{\|\mathbf{P}_R - \mathbf{P}_L\|}{2}$, setengah-tinggi & setengah-kedalaman $h_y = h_z = \text{clamp}(0.44 \cdot \|\mathbf{P}_R - \mathbf{P}_L\|, 26, 200) \cdot (0.20 + 0.80 \cdot \text{size\_ramp})$ yang mengembang mulus saat kedua telapak tangan mulai dipisahkan perlahan dari posisi rapat.
     - Menggunakan basis ortonormal $\mathbf{R}_{\text{cube}}$ dari inverse-perspective $\mathbf{P}_R - \mathbf{P}_L$ dengan kemiringan pandang konstan $20^\circ$, sehingga **sisi kiri ($u = -1$) selalu menempel presisi di Telapak Kiri** dan **sisi kanan ($u = +1$) selalu menempel presisi di Telapak Kanan** — saat satu tangan digerakkan naik-turun, didekatkan, atau dijauhkan, kubus langsung ikut berotasi 3D dan memanjang/memendek secara responsif.
     - Dilengkapi *anchor bracket / glowing node* di kedua sisi yang terhubung ke telapak tangan, serta indikator *charging orb* saat kedua telapak dirapatkan.
   - **Bentuk Lingkaran/Bola 3D ($\alpha = 1$)**:
     - Setiap titik $(u, v, w)$ dipetakan analitis ke permukaan bola satuan (distribusi grid seragam tanpa penumpukan di kutub):
       $$x_s = u\sqrt{1 - \frac{v^2}{2} - \frac{w^2}{2} + \frac{v^2 w^2}{3}}, \quad y_s = v\sqrt{1 - \frac{w^2}{2} - \frac{u^2}{2} + \frac{w^2 u^2}{3}}, \quad z_s = w\sqrt{1 - \frac{u^2}{2} - \frac{v^2}{2} + \frac{u^2 v^2}{3}}$$
     - Ditambah *ambient 3D rotation* halus serta garis meridian/ekuator opsional yang fade-in sesuai $e$ agar identik dengan estetika bola wireframe neon pada gambar referensi ke-3.
   - **Morphing Halus**:
     $$\mathbf{p}(e) = (1 - e)\,\mathbf{p}_{\text{cube}} + e\,\mathbf{p}_{\text{sphere}}$$
2. **Estetika Hologram & Bloom Glow**:
   - Proyeksi perspektif 3D dengan *depth cueing* (garis di sisi depan lebih terang & tegas, sisi belakang lebih redup).
   - Isian bidang semi-transparan tipis + **multi-pass neon bloom glow** (render wireframe ke layer glow resolusi setengah $\to$ Gaussian blur $\to$ additive blend ke frame $\to$ garis inti anti-aliased `cv2.LINE_AA` di atasnya).
   - Transisi warna halus: **Electric Cyan (`#00F0FF`)** pada mode Kubus 3D $\leftrightarrow$ **Neon Green (`#39FF14`)** pada mode Bola 3D.

---

### 3.8 HUD & Kontrol Interaktif (`src/hud_overlay.py` & `main.py`)
- **Overlay Skeleton Tangan**: menggambar 21 landmark + koneksi tulang tangan (warna cyan untuk satu tangan, hijau neon untuk tangan satunya, titik ujung jari merah) seperti gambar referensi ke-3.
- **Status Badge Kiri Atas**: menampilkan jumlah tangan terdeteksi & mode aktif (mis. `2 hands detected | 3D CUBE`, `MORPHING...`, `3D SPHERE`, atau `HUSS!`).
- **Hotkey Keyboard**:
  - `Q` / `ESC`: Keluar aplikasi.
  - `H`: Toggle tampilan skeleton tangan (default: ON).
  - `D`: Toggle mode debug (tampilkan garis `torso_mid_x`, kecepatan swipe, nilai `pinch_ratio`, nilai `morph_alpha`, dan FPS).
  - `M`: Mute / Unmute sound effect.
  - `SPACE`: Trigger manual SFX *"Huss"* + subtitle untuk cek cepat audio & visual.

---

## 4. Urutan Tahapan Implementasi

1. **Tahap 1 — Konfigurasi & Setup Aset**: buat `config.py` dan `scripts/setup_assets.py` (download `hand_landmarker.task` & `pose_landmarker_lite.task`, ekstrak `assets/huss_sfx.wav` dari `huss.mp3` detik `2.25s–2.48s`).
2. **Tahap 2 — Core Tracking & Audio**: implementasikan `src/tracker.py` (MediaPipe 1.2 Tasks + smoothing) dan `src/audio_engine.py` (polyphonic `sounddevice` mixer).
3. **Tahap 3 — Fitur "Huss" Gesture & Subtitle FX**: implementasikan `src/gesture_huss.py` (deteksi silang kanan $\to$ kiri & kiri $\to$ kanan) dan `src/subtitle_fx.py` (subtitle bold highlight mencolok + slash FX).
4. **Tahap 4 — Fitur 3D Hologram & Smooth Morph**: implementasikan `src/gesture_3d.py` (2-hand anchors, pinch hysteresis, smooth morph state) dan `src/holo_renderer.py` (Spherified-Cube $\leftrightarrow$ Sphere + neon bloom glow).
5. **Tahap 5 — HUD & Main App Integration**: implementasikan `src/hud_overlay.py` dan `main.py` untuk menyatukan seluruh pipeline real-time dengan hotkey kontrol.

---

## 5. Checklist Pengujian Manual (Setelah Implementasi)

Aplikasi dijalankan dengan:
```powershell
C:\laragon\bin\python\python-3.10\python.exe main.py
```
Poin yang nanti dapat diuji secara manual:
- [ ] Gerakkan tangan kanan menyilang ke kiri $\to$ bunyi 1x *"Huss"* keluar instan + subtitle highlight mencolok muncul.
- [ ] Gerakkan tangan kiri menyilang ke kanan $\to$ bunyi 1x *"Huss"* keluar instan + subtitle highlight mencolok muncul.
- [ ] Gerakan silang bergantian cepat (*HUS HUS HUS*) $\to$ audio tidak terpotong kasar, combo subtitle aktif, tidak double-trigger saat tangan diam.
- [ ] Angkat dan rapatkan kedua telapak tangan $\to$ indikator charging muncul, lalu saat dilepas perlahan Kubus/Rectangle 3D mengembang mengikuti jarak telapak tangan dengan kedua sisinya terus menempel responsif (termasuk saat satu tangan digerakkan naik/turun).
- [ ] Dari posisi 2 tangan (Kubus 3D), lakukan **Pinch** $\to$ Kubus 3D ber-morph mulus menjadi Bola/Lingkaran 3D tanpa patah/kedip.
- [ ] Lepaskan **Pinch** sambil tetap memperlihatkan 2 tangan $\to$ Bola 3D ber-morph balik secara mulus menjadi Kubus 3D.
- [ ] Lakukan **Pinch** dulu (Bola 3D), lalu buka dan tampilkan kedua tangan $\to$ transisi tetap mulus menjadi Kubus 3D.

---

## 6. Keputusan Terkonfirmasi (Approved by User)

Seluruh poin konfirmasi telah disetujui dengan tambahan aturan *summon* Kubus 3D:

1. **Syarat Pinch saat 2 tangan terlihat — Confirmed (Default):** Minimal **1 tangan pinch** (atau kedua tangan pinch) memicu morph ke Bola 3D.
2. **Gaya Subtitle "HUSS" — Confirmed (Default):** Combo dinamis (`HUSS!` $\to$ `HUSS HUSS!` $\to$ `HUSS HUSS HUSS!`) dengan kata terbaru di-highlight neon mencolok.
3. **Potongan Audio `huss.mp3` detik 2 — Confirmed (Default):** HUS #1 (`2.25s – 2.48s`).
4. **Warna & Gaya 3D Hologram — Confirmed (Default):** **Kubus 3D Electric Cyan** $\leftrightarrow$ **Bola 3D Neon Green** (wireframe hologram menyala).
5. **Summon & Responsivitas Kubus 3D — Confirmed (Tambahan User):** Kubus baru aktif setelah kedua telapak tangan dirapatkan terlebih dahulu, kemudian mengembang mengikuti jarak telapak saat dilepas perlahan dengan sisi kiri/kanan menempel presisi dan responsif di masing-masing telapak tangan.
