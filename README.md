# live-wallpaper-skill

English | [简体中文](./README_CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-live--wallpaper-purple.svg)](./skills/live-wallpaper/SKILL.md)

Turn any static illustration, anime artwork, or photograph into a **4K (3840×2160) seamless looping live wallpaper** — fully automated by an AI Agent Skill.

<table>
  <tr>
    <th width="50%">Static Base Image</th>
    <th width="50%">4K Seamless Live Output (Preview GIF)</th>
  </tr>
  <tr>
    <td width="50%"><img src="assets/demo_static.jpg" alt="Static Base Image" width="100%" /></td>
    <td width="50%"><img src="assets/demo_live.gif" alt="4K Seamless Live Output" width="100%" /></td>
  </tr>
</table>

<sub><i>Demo artwork credit: @xiriusmoon (Xirius猫ノ月) · Character: Femme Soûle. Used for non-commercial technical demo only; excluded from MIT License.</i></sub>

---

## Features

The `live-wallpaper` skill orchestrates a 4-stage end-to-end pipeline:

1. **Locked-Camera 720p Loop Generation (`gflow-cli`)**
   - Visually inspects the input artwork for animatable elements (eyes, hair, fabric, wings, water ripples, glowing particles).
   - Locks the static image as both the **Start Frame** and **End Frame** to generate a seamless 720p loop (`flow_720p.mp4`) with zero camera pan or zoom.
2. **Corner Watermark Detection & Color-Matched Repair (`scripts/process_wallpaper.py`)**
   - Compares the four corners of the generated video against the clean reference image using OpenCV and FFmpeg.
   - Automatically detects static corner watermarks and repairs them with a Gaussian-feathered mask and MAD-robust border color/luminance matching (`clean_720p.mp4`). If no watermark is present, streams are copied losslessly without touching animated corners.
3. **4x AI Upscaling to 4K on Google Colab T4 (`scripts/colab_upscale.py`)**
   - Uploads `clean_720p.mp4` and a zero-dependency pure PyTorch Real-ESRGAN runner (`scripts/colab_upscale.py`) to a Google Colab T4 GPU runtime.
   - Supports `realesr-animevideov3` (anime/illustrations) and `realesrgan-x4plus` (photorealistic scenes), encoding the final `4K_wallpaper.mp4` at 3840×2160 (`libx264`, `yuv420p`, CRF 16).
   - Falls back to local `realesrgan-ncnn-vulkan` when Colab quota is unavailable.
4. **Verification & Automatic Cleanup**
   - Verifies the 3840×2160 output stream with `ffprobe` for zero decode errors.
   - Cleans up intermediate frames and temporary 720p files, and disconnects the Colab runtime to preserve GPU quota.

---

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── README_CN.md
├── .gitignore
└── skills/
    └── live-wallpaper/
        ├── SKILL.md
        └── scripts/
            ├── colab_upscale.py
            └── process_wallpaper.py
```

---

## Quick Install

Install the skill directly into your AI coding agent environment via `skills`:

```bash
npx skills add oVu-Lab/live-wallpaper-skill
```

Compatible with **Antigravity**, **Claude Code**, **Codex**, **Cursor**, and any agent supporting the open Agent Skills specification.

---

## Prerequisites & Auth

Before running the skill for the first time, ensure the following tools and credentials are ready on your host machine:

### 1. System Tools & Python Dependencies

- **FFmpeg / FFprobe**
  ```bash
  # macOS (Homebrew)
  brew install ffmpeg
  ```
- **Python 3 image processing packages** (used by `scripts/process_wallpaper.py`):
  ```bash
  pip install opencv-python numpy
  ```

### 2. Install & Authenticate `gflow-cli`

Install `gflow-cli` and complete sign-in so your terminal can generate 720p start/end-frame loops via Google Flow:

```bash
uv tool install gflow-cli
```

### 3. Google Colab OAuth2 / ADC Authorization

> **Important Gotcha**: Before running `colab` CLI commands for the first time, open Google Colab in your browser (`https://colab.research.google.com/`), sign in with your Google account, and accept the Terms of Service. Skipping this step causes CLI session creation to fail.

Once accepted in the browser, verify your host CLI authorization:

```bash
colab sessions
```

If prompted for authentication, fall back to Application Default Credentials (ADC):

```bash
colab --auth=adc sessions
```

---

## Usage

### One-Liner

Place your static image (`.png`, `.jpg`, `.jpeg`, or `.webp`) in your working directory and tell your agent:

```text
Use the live-wallpaper skill to turn ./wallpaper.png into a 4K seamless looping live wallpaper.
```

### Zero-Config Super Prompt

Copy and paste this prompt directly to your AI Agent for full end-to-end execution with explicit quality checks and host-mode `colab` handling:

```text
Load the live-wallpaper skill, detect the static base image in the target directory, and run the full 4K seamless looping live wallpaper pipeline:

1. Visually inspect the artwork for animatable elements (hair strands, clothing hem, blinking eyes, wings, water ripples, floating particles, or ambient light) and generate a 720p start/end-frame locked loop `flow_720p.mp4` via `gflow-cli` (disable cloud upscaling).
   - Prompt template:
     "Strictly locked-off static camera, zero camera movement, zero pan, zero zoom. Seamless looping live wallpaper animation preserving the exact artwork, subtle natural motion: <fill in specific local micro-motions based on the image>."
   - Extract frames at 0s/2s/4s/6s to verify motion; if the subject is completely static, strengthen motion keywords and retry once.
2. Run `scripts/process_wallpaper.py --skip-upscale` to detect and repair any static corner watermark, exporting `clean_720p.mp4`.
3. Execute all `colab` CLI commands with host permissions (never inside a sandbox). Connect to a Colab T4 GPU runtime, upload `clean_720p.mp4` and `scripts/colab_upscale.py` to `/content/`, and run 4x upscaling (`realesr-animevideov3` for anime/illustrations or `realesrgan-x4plus` for photos) with a >600s exec timeout, then pull `4K_wallpaper.mp4` back to the image directory.
4. Validate `4K_wallpaper.mp4` at 3840x2160 with `ffprobe`, remove temporary frames and intermediate 720p videos, and release the Colab runtime.
```

---

## macOS Setup

To use your generated `4K_wallpaper.mp4` as a desktop wallpaper on macOS, remux it losslessly into a `.mov` container in one second:

```bash
ffmpeg -i 4K_wallpaper.mp4 -c copy -movflags +faststart 4K_wallpaper.mov
```

If your wallpaper app prefers hardware-encoded HEVC `.mov`:

```bash
ffmpeg -i 4K_wallpaper.mp4 -c:v hevc_videotoolbox -q:v 65 -tag:v hvc1 -movflags +faststart -an 4K_wallpaper.mov
```

Load `4K_wallpaper.mov` (or `4K_wallpaper.mp4`) into lightweight macOS live wallpaper tools such as **LiveWall** or **VideoPaper** to set it on your desktop.

---

## License

Released under the [MIT License](./LICENSE).
