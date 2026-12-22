# GNM Head Generator for 3ds Max

[![Donate ❤️](https://img.shields.io/badge/Donate-PayPal-00457C?style=flat-square&logo=paypal&logoColor=white)](https://www.paypal.com/donate/?hosted_button_id=LAMNRY6DDWDC4)
[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-ea4aaa?style=flat-square&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/imanshirani)
![3dsmax](https://img.shields.io/badge/Autodesk-3ds%20Max-0696D7?style=flat-square&logo=autodesk)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)
[![Public source v0.0.3](https://img.shields.io/badge/version-0.0.3-orange)](constants.py)

[Public releases](https://github.com/imanshirani/GNM-Bridge-for-3ds-Max/releases) · [v0.0.2](https://github.com/imanshirani/GNM-Bridge-for-3ds-Max/releases/tag/GNM-Bridge-for-3ds-Max.0.0.2) · [v0.0.1](https://github.com/imanshirani/GNM-Bridge-for-3ds-Max/releases/tag/GNM-Bridge-for-3ds-Max)

A parametric 3D human head generator plugin for **3ds Max 2025 / 2026 / 2027**, powered by [Google's GNM (Generative Neural Mesh)](https://github.com/google/GNM) model.

Generate, randomize, and animate realistic human head meshes directly in 3ds Max using identity sliders, expression controls, pose controls, and AI-powered lip sync — all in real time.

**Version 0.0.4** adds local photo and video [Prediction](#gnm-prediction), Android [Face Live Link](#face-live-link-with-android), and [68 named OpenXR expression controls](#expression-tab). See [CHANGELOG.md](CHANGELOG.md) for the changes since 0.0.3.

---

## GNM 0.0.5 for Sponsors

Version 0.0.5 brings **GNM Body V4** into the same 3ds Max plugin as Head V3. It adds live Body controls, fitting from an existing GNM head, linked facial expressions and animation, and a standing-height control in centimeters. See the [0.0.5 changelog](CHANGELOG.md#005--sponsor-edition).

If these features would help with your work and you would like to support continued development, thank you for considering sponsorship. Your support helps me make time for testing, documentation, and future updates. [Visit my GitHub Sponsors page](https://github.com/sponsors/imanshirani).

**Access setup is in progress.** The planned options are:

- **$5 per month** through the **GNM 0.0.5 Access** tier. When the tier is available, accept GitHub's repository invitation and download the ZIP from the invited repository's Releases page.
- **A one-time amount of your choice.** Once this option is available, use the custom amount on GitHub Sponsors. Repository access for a custom contribution is arranged manually after payment.

Please wait until the access options are announced before contributing specifically to unlock this version. To install, extract the ZIP and open `launch.py` in 3ds Max via **Scripting → Run Script**.

---

## Screenshots

<!-- > *(Add screenshots here)* -->

### Head Generator

![Head mesh and GNM tools in the 3ds Max viewport](etc/ScreenshotA.png)

| Shape | Expression |
| --- | --- |
| ![Head shape controls](etc/ScreenshotB.png) | ![Facial expression and pose controls](etc/ScreenshotC.png) |

| Presets | Animation |
| --- | --- |
| ![Saved head presets](etc/ScreenshotD.png) | ![Animation and lip sync controls](etc/ScreenshotE.png) |

### Prediction, Face Live Link, and OpenXR previews

![GNM 0.0.4 Shape tab in 3ds Max](etc/GNM-004-Main.png)

![GNM Prediction with detected and fitted facial landmarks](etc/GNM-004-Prediction.png)

![Face Live Link with mapped Morpher channels and camera preview](etc/GNM-004-Face-Live-Link.png)

![GNM OpenXR expression controls](etc/GNM-004-OpenXR.png)

### Body V4 preview in 0.0.5

| Body V4 in the Wave pose | Body controls in 3ds Max |
| --- | --- |
| ![GNM Body V4 mesh rendered in the Wave pose](etc/GNM-005-Body-Render.png) | ![Body pose controls and 170 cm standing height](etc/GNM-005-Body-Controls.png) |


---

## Features

| Tab | What it does |
|-----|-------------|
| **Shape** | 15 identity sliders (face width, jaw, brow, cheekbones, nose, etc.) + Gender slider (Female ↔ Male) |
| **Expression** | 78 expression sliders in 5 anatomical groups: Lower Face / Mouth / Jaw, Left Eye, Right Eye, Tongue, Pupils |
| **Expression — Pose** | 8 pose controls: Head nod/turn/tilt, Neck, Left eye / Right eye directions |
| **Presets** | Save/load presets with categories and viewport thumbnail previews |
| **Animation** | GNM keyframes, live timeline scrubbing, Bake to Timeline (Morpher modifier), Save/Load JSON |
| **Population** | Batch-generate a grid of random heads with configurable count, columns, spacing, and seed |

**Lip Sync from Audio:**
- **Rhubarb** — rule-based, instant, no download after setup (~8 MB binary)
- **Wav2Vec2 (Offline AI)** — Facebook's speech recognition model, no API key, works fully offline after first download

---

## What Gets Downloaded

Everything is downloaded automatically on first use:

| Component | Size | When |
|-----------|------|------|
| GNM Model (Google) | ~15 MB | First setup |
| Python packages (h5py, scipy, trimesh, …) | ~50 MB | First setup |
| Rhubarb Lip Sync binary | ~8 MB | First setup |
| PyTorch CPU | ~200 MB | First Wav2Vec2 use |
| Wav2Vec2 Model (Facebook) | ~378 MB | First Wav2Vec2 use |
| **Total (first run)** | **~650 MB** | Cached — never re-downloaded |

All files are stored in `GNM/vendor/` alongside the plugin.

---

## Requirements

- **3ds Max 2025, 2026, or 2027**
- Internet connection (first run only)
- ~700 MB free disk space (if using Wav2Vec2 lip sync)

---

## Installation

### 1. Copy the plugin

Place the `GNM` folder anywhere on your machine, for example:

```
C:\3ds max python\GNM\
```

### 2. Run from the Max Python Listener

Open the **MAXScript Listener**, switch to the **Python** tab, and run:

```python
import sys
sys.path.insert(0, r"C:/3ds max python")   # ← adjust to your path
import GNM.launch
GNM.launch.launch()
```

> **Tip:** Save this as a MAXScript macro or toolbar button to open the tool in one click.

### 3. First-time setup

The **Setup** page appears on first run. Click **Install & Setup GNM** to:

1. Download the GNM repository from GitHub (~15 MB)
2. Extract it to `GNM/vendor/`
3. Install all required Python packages into 3ds Max's Python
4. Download and extract the Rhubarb Lip Sync binary (~8 MB)

This takes **2–5 minutes** depending on internet speed. PyTorch and Wav2Vec2 are downloaded separately the first time you click **Wav2Vec2 Lip Sync**.

---

## Compatibility

| 3ds Max | Python | NumPy |
|---------|--------|-------|
| 2025 | 3.11 | `numpy < 2` (1.x) |
| 2026 | 3.12 | `numpy < 2` (1.x) |
| 2027 | 3.13 | `numpy >= 2` (2.x) |

The installer detects your Python version and installs the correct NumPy automatically.

---

## Usage

### GNM Prediction

1. Open **Shape → Create Head from Photo**, then browse for a photo with one clearly visible face.
2. Click **Analyze Photo**. **Refine with Dense Landmarks** is enabled by default. It fits the GNM geometry and camera to the detected points. Disable it for a faster initial prediction. Teal dots are the detected points and orange dots are the fitted projections.
3. Click **Create Head** to add an editable GNM mesh. Enable **Use Photo Expression** and **Use Photo Head and Eye Pose** to carry those estimates into the mesh. The sliders and **Use Selected** can edit or reload the saved parameters.
4. Enable **Add Photo-Matched Camera and Comparison Mesh** if you want to inspect the full fitted camera projection. Switch the viewport to the camera named for the generated head. The comparison uses a separate mesh and source plane.

**Add Photo Reference Plane** places the photo on a separate textured plane behind the head. GNM estimates its scale and position from facial landmarks. Use the **Front** view in shaded mode, select the head, and press **Alt+X** to see the photo through the mesh. The plane can be moved and scaled separately. For a .max file shared with another machine, include the plane's external bitmap from the Prediction references folder.

**Photos of the Same Person** fits one shared identity with separate expressions and poses. **Photos of Different People** fits each portrait independently. Choose an analyzed portrait from the results menu before creating a mesh. Multi-photo analysis accepts 2–20 inputs.

**Single-Person Video** tracks one face and estimates a shared identity with changing expression, head pose and eye pose. Choose the first source frame and analyze 2–300 frames per pass. Enable **Refine Video with Dense Landmarks** for temporal optimization. This adds CPU processing time. Set the Max timeline to the desired start frame, click **Create Animated Head**, and save the linked `.pc2` point cache. Keep the cache with the Max scene. **Include Dense Landmarks in JSON** adds the detected and projected points for each frame to the export. Timing uses the video file's reported FPS. Keep one face visible throughout the clip.

**Estimate 68 OpenXR Channels** includes named expression weights and estimated gaze in **Export Prediction**. Video export applies the OpenXR signal postprocessors. To key a compatible rig directly, select one mesh with a populated Morpher and matching OpenXR names, move to the desired start frame, and click **Write OpenXR Keys to Selected Morpher**. The JSON also includes the fitted head and eye rotations.

The first analysis downloads about 2 GB of models. Processing runs locally. The integrated package includes Shape, Expression, Presets, Animation, Population, Lip Sync, and Face Live Link. Prediction sets up its own background runtime and caches assets under `%LOCALAPPDATA%\GNM\Prediction`.

For an older head that disappears in Wireframe, select the head in shaded view and use **Settings → Repair Wireframe Edges**. New heads show the GNM quad outlines automatically.

### Face Live Link with Android

1. On a supported Android phone, connect a data-capable USB cable and choose **Webcam** in the phone's USB options. Enter the phone's Windows camera index in GNM, starting with `0`. If that opens another camera, try `1` or `2`.
2. If your phone has no USB Webcam mode, use an Android camera app that exposes an HTTP MJPEG stream. Connect the phone and PC to the same Wi-Fi, start the stream, and copy its **video stream** URL into GNM. For example, an IP Webcam stream may be available at `http://192.168.1.10:8080/video`.
3. Open **Face Live Link** at the top of GNM. Select one character mesh and click **Use Selected Character**. Pick its Morpher modifier and map the populated channels you want to drive. Matching names such as `jawOpen` and `eyeBlinkLeft` map automatically. Adjust channel gains and save your mapping to reuse it.
4. Click **Start Preview**. The first run needs internet access and a standalone Windows Python 3.10 or newer installed with the Python Launcher (`py`). GNM installs the camera runtime separately under `%LOCALAPPDATA%\GNM\FaceLiveLink`. Face tracking runs on the PC. Once tracking starts, relax your face and click **Calibrate Neutral**.
5. Click **Record Take**, perform, then click **Stop Recording** and **Stop Preview**. Choose the scene frame where the take begins and click **Write Keys**. GNM restores the original preview weights and controllers before writing. It asks for a different starting frame if a mapped track already has keys inside the destination range. Edit the resulting tracks in the Curve Editor.

If the phone stream appears sideways or upside down, set **Camera image rotation** before starting the preview. Use **90° left (CCW)** when the top of your head appears on the right side of the video. Calibrate neutral again after changing the image rotation.

**Show Camera Video** displays the corrected camera image inside Face Live Link. To check the camera before binding a character, leave it enabled and click **Start Preview**.

The frame-rate line reports the decoded camera stream, processed tracking frames, video updates shown in Max, and rig updates when a character is bound. Video preview is capped at 24 fps. In **Mirror**, choose **Video only** for a selfie view, or **Input & tracking** to flip the video before face and head tracking. Calibrate again after changing the tracking orientation.

To record head turns, nods, and tilts along with the Morpher weights, enable **Track Head Rotation** before starting the preview. For a standalone GNM head, use **Set GNM Neck Pivot** once before animating it. For a rigged character, select its head rotation control in the viewport and click **Use Selected Head Control**. Start the preview and look straight at the camera when you click **Calibrate Neutral**. **Write Keys** writes the head rotation and face curves together.

### Shape tab

Move the **identity sliders** to sculpt the head shape.

- **Reset All** — return all identity sliders to zero
- **Randomize** — fill with random values
- **Gender slider** — blend between statistically average female and male face
- **Create New Mesh** — generate a new mesh with current settings
- **Use Selected** — select an existing GNM mesh in the viewport, then click to load its identity into the sliders

### Expression tab

Click **OpenXR Controls** for 68 named controls grouped by jaw, lips, eyes, brows, cheeks, nose, and tongue. They blend on top of the current expression and update the same GNM mesh as the PCA sliders. **Reset OpenXR Controls** restores the starting expression and gaze. The existing **Add Keyframe** writes the resulting expression and eye rotations to the timeline data.

The bundled control matrix is derived from Google GNM v4 and distributed under Apache 2.0. [OpenXR conversion](https://github.com/google/GNM/blob/90ba15b0d4ab97c32414a363463f66e8e9215b18/gnm/shape/conversion/README.md) · [GNM v4 shape models](https://huggingface.co/google/gnm-v4/tree/e79c193317f634d9d608118cd15035fe7ed69a03) · [OPENXR-LICENSE.txt](OPENXR-LICENSE.txt)

Five collapsible groups of sliders control facial expressions. Pose controls at the top rotate head, neck, and eyes.

### Presets tab

1. Set a **Name** and optional **Category**, click **Save Preset**
2. Browse the gallery (3 per row, with viewport thumbnails)
3. **Double-click** to load, **right-click** for Load / Rename / Set Category / Delete

### Animation tab

#### Basic keyframe workflow

1. Set sliders for frame 0 → click **Add Keyframe**
2. Move the Max timeline to another frame, adjust sliders → **Add Keyframe**
3. Click **Arm Animation** — scrubbing the timeline updates the mesh live
4. Click **Bake to Timeline** to create a Morpher modifier with real Max keys

#### Lip Sync from Audio

1. Browse a **WAV file**
2. Choose **Generate Lip Sync** (Rhubarb) or **Wav2Vec2 Lip Sync (Offline AI)**
3. Keyframes are applied automatically — use **Strength** to scale mouth movement intensity
4. **Clear Lip Sync** removes only lip-sync keyframes

| Control | Description |
|---------|-------------|
| **Arm / Disarm** | Toggle live timeline scrubbing |
| **Add Keyframe** | Snapshot current sliders at current frame |
| **Go To Frame** | Jump timeline to selected keyframe |
| **Delete / Clear All** | Remove keyframes |
| **Bake to Timeline** | Create Morpher modifier with real Max keys |
| **Save / Load JSON** | Persist keyframe list to `GNM/animation/` |
| **Strength** | Scale phoneme expression intensity (0.1 – 3.0) |

### Population tab

| Setting | Description |
|---------|-------------|
| Count | Total number of heads |
| Columns | Heads per row |
| Spacing X / Y | Distance between heads (cm) |
| Seed | Random seed for reproducibility |

---

## File Structure

```
GNM/
├── launch.py               ← Entry point
├── core.py                 ← Main UI (QDockWidget, all tabs)
├── gnm_bridge.py           ← GNM model interface, mesh creation, lip sync
├── wav2vec2_worker.py      ← Isolated subprocess for Wav2Vec2 inference
├── face_live_link.py       ← Android camera mapping, preview, and recording
├── face_live_worker.py     ← Isolated camera capture and face tracking
├── photo_prediction.py     ← Photo analysis and mesh creation dialog
├── photo_prediction_worker.py ← Isolated Google GNM Prediction runtime
├── setup_manager.py        ← Download, extract, install dependencies
├── constants.py            ← Version, colours, stylesheet, phoneme table
├── utils.py                ← QLogger helper
├── __init__.py
├── config.json             ← Installation state (auto-created)
├── phoneme_calibration.json ← Default lip sync calibration
├── presets/                ← Saved presets (JSON + PNG thumbnail)
├── animation/              ← Saved animation keyframe files
└── vendor/
    ├── GNM-main/           ← Google GNM repository
    ├── rhubarb/            ← Rhubarb Lip Sync binary
    └── wav2vec2/           ← Wav2Vec2 model cache (~378 MB)
```

---

## Resetting / Reinstalling

Click **⚙ → Reinstall** in the tool, or manually delete:

```
GNM/vendor/
GNM/config.json
```

Then reopen the tool — the Setup page appears again.

> If you installed on Max 2026 first, reinstalling on 2027 skips the download and only installs packages — much faster.

---

## Known Issues & Troubleshooting

### NumPy version conflict on 3ds Max 2025

**Symptom:** `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`

**Fix — run in the Max 2025 Python Listener:**
```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install",
                "--force-reinstall", "--user", "numpy<2"])
```
Then close and reopen 3ds Max 2025.

---

### Setup stuck at 0% on 3ds Max 2027

**Cause:** Max 2027 does not include `pip`. The installer bootstraps it via `ensurepip` (30–60 seconds, no visible progress). Wait for `pip ready.` in the log.

---

### Wav2Vec2 hangs on first use

**Cause:** PyTorch (~200 MB) and the Wav2Vec2 model (~378 MB) are downloaded from the internet on first use. This can take several minutes. Progress is shown in the log panel.

If your network blocks HuggingFace, the download will fail silently. Use Rhubarb instead, or download the model manually:

1. Visit [huggingface.co/facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h)
2. Download all files into `GNM/vendor/wav2vec2/`

---

### DirtyNotificationEventMonitor error

```
-- Error: DirtyNotificationEventMonitor call depth count < 0
```

Harmless Max internal warning. The tool continues normally. If it appears repeatedly, close and rerun `GNM.launch.launch()`.

---

### Gender slider has no effect

Requires `h5py` (installed automatically). If installed before h5py was added:
```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "--user", "h5py"])
```
Then reload the tool.

---

## Dependencies

All installed automatically during setup:

| Package | Purpose |
|---------|---------|
| `numpy` | Array math (1.x for Max 2025/2026, 2.x for Max 2027) |
| `h5py` | Read GNM decoder models without TensorFlow |
| `scipy` | Scientific computing (GNM dependency) |
| `trimesh` | Mesh utilities (GNM dependency) |
| `requests` | HTTP downloads |
| `torch` | PyTorch CPU — required for Wav2Vec2 |
| `transformers` | HuggingFace Transformers — Wav2Vec2 model |
| `absl-py` | Google utilities (GNM dependency) |
| `etils` | Google utilities (GNM dependency) |
| `immutabledict` | Immutable dicts (GNM dependency) |
| `importlib_resources` | Resource loading (GNM dependency) |
| `opt-einsum` | Optimised einsum (GNM dependency) |
| `rtree` | Spatial indexing (GNM dependency) |
| `tqdm` | Progress bars (GNM dependency) |
| `typeguard` | Runtime type checking (GNM dependency) |
| `opencv-python` | Image processing (GNM dependency) |

---

## Credits

- **GNM model:** [Google LLC](https://github.com/google/GNM) — Apache 2.0 License
- **Wav2Vec2 model:** [Facebook AI Research](https://huggingface.co/facebook/wav2vec2-base-960h) — Apache 2.0 License
- **Rhubarb Lip Sync:** [Daniel S. Wolf](https://github.com/DanielSWolf/rhubarb-lip-sync) — MIT License
- **Plugin:** Iman Shirani — [github.com/imanshirani/GNM-Bridge-for-3ds-Max](https://github.com/imanshirani/GNM-Bridge-for-3ds-Max/)

> **Note on the GNM model:** The GNM was trained on datasets using binary gender categories and four broad demographic groups. It does not represent all gender identities or the full diversity of the global population. See the [GNM README](https://github.com/google/GNM) for details.

---

## License

### This plugin — MIT License

```
MIT License

Copyright (c) 2025 Iman Shirani

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### GNM model — Apache 2.0 License

The GNM model is copyright Google LLC and licensed under the [Apache License 2.0](https://github.com/google/GNM/blob/main/LICENSE). This plugin downloads it directly from the official Google repository at runtime and does not redistribute it.
