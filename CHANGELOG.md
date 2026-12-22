# Changelog

All notable changes to GNM Head Generator for 3ds Max are documented here.

## [0.0.5] — Sponsor Edition

### Added

- GNM Body V4 alongside Head V3, with an editable full-body mesh and six real-time control tabs.
- Fitting from an existing Head mesh with a smooth neck transition, adjustable standing height, and ground placement.
- Linked Head presets, facial expressions, and timeline animation on the attached Body face. Bake the result to a native 3ds Max Point Cache.
- Full Body, Head, and Left Hand framing, Edgeflow and Wireframe display, and A-Pose, T-Pose, Wave, and Stride presets.

### Fixed

- The fitted face keeps the source head's material and UVs while the body uses its own viewport display.
- The Body panel uses the shared dark GNM theme.
- Direct launch works from renamed plugin folders, including names with spaces.
- Prediction recognizes common ARKit and MediaPipe Morpher channel names.

## [0.0.4] — 2026-12-19

### Added

#### GNM Prediction

- Build an editable head from one photo using local GNM inference and optional dense landmark refinement.
- Carry the predicted expression and head and eye pose into the mesh. Add a reference plane or a photo-matched camera and comparison mesh.
- Fit several photos to one shared identity or fit separate identities for different people.
- Analyze video with a fast pass or temporal refinement and create a native Max Point Cache (.pc2) for timeline playback.
- Export fitted parameters and 68 named OpenXR weights as JSON. Write weights directly to matching Morpher channels on a selected character.

#### Face Live Link

- Connect an Android phone over USB Webcam or Wi-Fi MJPEG. Preview the feed in 3ds Max, rotate it, and mirror the preview or tracking input.
- Map camera blendshapes to Morpher channels, calibrate a neutral pose, and record editable timeline keys.
- Capture head rotation through a rig control or a neck pivot on a standalone GNM head.
- Display camera, tracking, preview, and rig update rates. The video preview supports up to 24 FPS.

#### OpenXR Controls

- Edit 68 named expression controls with eye gaze and keyframe support on the existing GNM mesh.

### Documentation

- Added 3ds Max screenshots for the Shape tab, Prediction, Face Live Link, and OpenXR Controls.

### Fixed

- Restored quad outlines in Wireframe on newly generated heads and added a repair action for older heads.

---

## [0.0.3] — 2026-07-19

### Added

#### Wav2Vec2 Offline AI Lip Sync
- New **Wav2Vec2 Lip Sync (Offline AI)** button in the Animation tab
- Powered by [Facebook Wav2Vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) — no API key, no internet after first run
- Runs as an isolated subprocess so 3ds Max never imports torch directly (avoids DLL hang)
- WAV files are automatically resampled to 16kHz mono before inference
- Character-level CTC output mapped to 9 Preston Blair phoneme codes → GNM expression keyframes
- **Strength** spinner (0.1 – 3.0) to scale phoneme expression intensity
- Model (~378 MB) and PyTorch CPU (~200 MB) downloaded once, cached in `vendor/wav2vec2/`

#### Lip Sync from Audio (Rhubarb)
- New **Lip Sync from Audio** section in the Animation tab
- Powered by [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) (~8 MB, downloaded automatically)
- Browse a WAV file, set FPS, start frame, and blend frames (cross-fade between phonemes)
- **Generate Lip Sync** — runs Rhubarb in a background worker, converts 9 Preston Blair phoneme codes to GNM expression keyframes
- **Clear Lip Sync** — removes only lip-sync keyframes, leaving manual keyframes intact
- Phoneme → GNM expression mapping updated with richer multi-dimensional values (dims 200–215)
- Expression decoder used for calibration when h5py is available (150-dim lower-face slice)
- Sparse-detection: falls back to decoder output if calibration JSON has fewer than 15 non-zero dims per phoneme




---

## [0.0.2] — 2025-07-17

### Added

#### Animation tab
- New **Animation** tab with GNM keyframe storage and linear interpolation
- **Arm/Disarm** toggle — live mesh update on Max timeline scrub via `registerTimeCallback`
- **Add Keyframe** — snapshot current identity, expression, and rotation sliders at any frame
- **Go To Frame** — jump Max timeline to the selected keyframe
- **Delete / Clear All** keyframe controls
- **Bake to Timeline** — generates a Morpher modifier with real Max timeline keys for each GNM keyframe
- **Save / Load JSON** — persist and restore keyframe lists to `GNM/animation/`



#### Presets gallery
- Rebuilt Presets tab as a thumbnail gallery grid (3 per row, 128 × 128 px thumbnails)
- Viewport thumbnails captured automatically on preset save
- Category headers with collapse/expand and right-click rename
- Double-click to load, right-click context menu for Load / Rename / Set Category / Delete

#### Gender slider
- Female ↔ Male blend slider in the Shape tab
- Pure numpy + h5py inference — no TensorFlow required

#### About dialog
- GitHub repository link, Google GNM link, PayPal donate button
- Accessible from the ⚙ settings menu

#### Settings menu
- **Reveal Install Path** — opens the GNM plugin folder in Windows Explorer

### Fixed

- **DirtyNotificationEventMonitor error** on Max 2027 — removed `redrawViews()` from notification callbacks, deferred via `QTimer.singleShot`
- **Randomize not working on first click** — race condition resolved
- **UV mapping failure** — `Attempt to access deleted scene object` — UV assignment moved outside undo block
- **MAXScript `local` at top level** compile error — UV mapping rewritten with pymxs API
- **Max 2027 numpy missing on first launch** — replaced module-level `import numpy` with `_NUMPY_OK` flag

### Changed

- `update_max_mesh_vertices` and `create_max_mesh` no longer call `redrawViews()` directly
- `_apply_uvw` rewritten with pymxs Python API

---

## [0.0.1] — 2025-07-16

### Added

- Shape tab with 15 identity sliders
- Expression tab with 78 sliders in 5 collapsible anatomical groups
- Pose controls (head rotation, neck, eyes)
- Population tab — batch-generate a grid of random heads
- Live mesh update with 400 ms debounce on slider change
- UV texture coordinates (channel 1) on all generated meshes
- Z-up coordinate system, scale GNM metres → 3ds Max centimetres (×100)
- "Use Selected" — load identity from an existing GNM mesh
- First-run setup wizard: downloads GNM from GitHub, installs Python dependencies
- Max 2025 / 2026 / 2027 compatibility
