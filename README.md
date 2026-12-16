# live-wallpaper-skill

English | [简体中文](./README_CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-live--wallpaper-purple.svg)](./skills/live-wallpaper/SKILL.md)
[![Output: 4K UHD](https://img.shields.io/badge/Output-4K%20Landscape%20%26%20Portrait-ff4081.svg)](#architecture)
[![GPU: Colab T4 + Local Vulkan](https://img.shields.io/badge/GPU-Colab%20T4%20%7C%20Local%20Vulkan-00c853.svg)](#optional-local-gpu-fallback-realesrgan-ncnn-vulkan)

Turn any static illustration, anime artwork, or photograph into a **4K (3840×2160 landscape or 2160×3840 portrait) seamless looping live wallpaper** — fully automated by an AI Agent Skill, with **zero local GPU required**.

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

## Architecture

```mermaid
flowchart LR
    A["Static Base Image<br/>(16:9 or 9:16)"] --> B["1. Locked-Camera 720p Loop<br/>gflow-cli (omni-1.2-flash)"]
    B --> C{"Multi-Region Visual QA<br/>Eyes · Liquids · Full Frame"}
    C -- "Glitch / Static" --> B
    C -- "Pass" --> D["2. Clean, Slow-Mo & Trim<br/>process_wallpaper.py"]
    D --> E["3. Streaming 4x AI Upscale<br/>Colab T4 GPU (or Local Vulkan)"]
    E --> F["4. 1.0s Circular Crossfade<br/>True Seamless 4K Loop"]
    F --> G["4K_wallpaper.mp4<br/>3840x2160 / 2160x3840"]
```

---

## Why This Skill? (Battle-Tested Engineering)

Most naive "image-to-video + upscale" workflows break in subtle ways. `live-wallpaper` encodes real production fixes directly into the skill and scripts:

| Common Failure Mode | How `live-wallpaper` Solves It |
| :--- | :--- |
| **Melted eyes / heterochromia color swap** | Enforces `omni-1.2-flash` (avoids buggy `veo-lite`), explicitly locks asymmetric eye colors in prompts, and requires 1s-interval cropped eye QA before upscaling. |
| **Frozen liquids or overly fast sloshing** | Prioritizes hard-to-activate liquid clauses first without negative suppressors; slows accurate-but-fast native physics cleanly via single-pass FFmpeg optical flow (`aobmc + bidir + epzs + vsbmc`). |
| **Stiff loop seam & vanishing petals** | Trims Flow's forced pop-in/out heads & tails (`0.5s` / `1.0s`) and applies a **1.0s circular cosine crossfade** at 4K so particles loop continuously without popping. |
| **Static corner watermarks** | Scans all 4 corners against an aspect-matched reference image, repairing detected watermarks with MAD-robust border color matching and Gaussian feathering. |
| **Colab WebSocket drops & disk full** | Launches `colab_upscale.py` detached with a `DONE` sentinel, polls via HTTP `colab ls`, streams frames directly into FFmpeg (zero 4K PNG disk I/O), and auto-tiles on CUDA OOM. |
| **Portrait wallpapers squashed to 16:9** | Auto-detects orientation end-to-end (`16:9` → `3840×2160`, `9:16` → `2160×3840`) across `gflow`, Colab, and local fallback. |

---

## Quick Install

Install the skill directly into your AI coding agent environment:

```bash
npx skills add oVu-Lab/live-wallpaper-skill
```

Compatible with **Antigravity**, **Claude Code**, **Codex**, **Cursor**, and any agent supporting the open Agent Skills specification.

---

## Prerequisites, Companion Skills & Optional Tools

### 1. System Tools & Python Dependencies

- **FFmpeg / FFprobe** (5.0+ recommended):
  ```bash
  # macOS (Homebrew)
  brew install ffmpeg
  ```
- **Python 3 image processing packages** (used by `scripts/process_wallpaper.py`):
  ```bash
  pip install opencv-python numpy
  ```

### 2. Companion Skill & CLI: `ffroliva/gflow-cli` (Required)

This skill delegates 720p locked-camera animation to [`ffroliva/gflow-cli`](https://github.com/ffroliva/gflow-cli). Install both the CLI and (optionally) its companion agent skill so your agent knows all `gflow` flags and auth recovery flows:

```bash
# Install the gflow CLI + Playwright Chromium
uv tool install gflow-cli
uvx --from gflow-cli playwright install chromium

# (Recommended) Install the companion gflow-cli agent skill
npx skills add ffroliva/gflow-cli

# Sign in once with your Google Flow account and verify
gflow auth login
gflow auth status
```

### 3. Google Colab CLI (Recommended for Free Cloud T4 GPU)

Cloud 4K upscaling runs on a free Google Colab T4 GPU via `google-colab-cli`:

```bash
uv tool install google-colab-cli
```

> **Important Gotcha**: Before running `colab` CLI commands for the first time, open [Google Colab](https://colab.research.google.com/) in your browser, sign in, and accept the Terms of Service. Skipping this causes CLI session creation to fail.

Verify host authorization:

```bash
colab sessions
# If unauthenticated, fall back to ADC:
colab --auth=adc sessions
```

### 4. Optional Local GPU Fallback: `realesrgan-ncnn-vulkan`

If you want offline 4K upscaling (Apple Silicon / AMD / NVIDIA Vulkan) when Colab quota is unavailable:

1. Download the latest `realesrgan-ncnn-vulkan` release from [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases) (e.g. `realesrgan-ncnn-vulkan-v0.2.0-macos.zip`).
2. Extract it into `tools/realesrgan-ncnn-vulkan/` so the binary sits at `tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan` alongside its `models/` folder.
3. On macOS, grant execution permission if needed:
   ```bash
   chmod +x tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan
   ```

---

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── README_CN.md
├── .gitignore
├── assets/
│   ├── demo_static.jpg
│   └── demo_live.gif
└── skills/
    └── live-wallpaper/
        ├── SKILL.md
        └── scripts/
            ├── colab_upscale.py       # Zero-dependency streaming PyTorch 4x upscaler (4K landscape/portrait)
            └── process_wallpaper.py   # 4-corner watermark repair, optical-flow slow-mo, trim & circular crossfade
```

---

## Usage

### One-Liner

Place your static image (`.png`, `.jpg`, `.jpeg`, or `.webp`) in your working directory and tell your agent:

```text
Use the live-wallpaper skill to turn ./wallpaper.png into a 4K seamless looping live wallpaper.
```

### Zero-Config Super Prompt

Copy and paste this prompt for full end-to-end execution with orientation detection, multi-region QA, detached Colab execution, and seamless 4K crossfading:

```text
Load the live-wallpaper skill, detect the static base image and its orientation (16:9 or 9:16) in the target directory, and run the full 4K seamless looping live wallpaper pipeline:

1. Generate a 720p start/end-frame locked loop `flow_720p.mp4` via `gflow video i2v` using `--model omni-1.2-flash --resolution 720p --duration 8` (never `veo-lite`). Put hard-to-activate micro-motions (liquids, water, embers, secondary creatures) first in the prompt with steady positive cadence, protect eye colors during blinking, and keep particles away from faces.
2. Extract 1s-interval cropped grids (eyes/face, key props/liquids, full frame) for visual QA. Reroll at 720p if any artifact or dead motion appears. If native motion is physically accurate but slightly fast, apply single-pass optical-flow slow-mo (`--slow-factor 1.5` or `1.6`).
3. Run `scripts/process_wallpaper.py --trim-start 0.5 --trim-end 1.0 --skip-upscale` to repair any static corner watermarks, strip audio, and trim stiff start/end frames into `clean_720p.mp4`.
4. Execute all `colab` CLI commands with host permissions. Upload `clean_720p.mp4` and `scripts/colab_upscale.py` to a Colab T4 GPU runtime, launch `colab_upscale.py` detached with `&& touch /content/DONE`, poll via HTTP `colab ls`, download `4K_raw.mp4`, and stop the Colab runtime.
5. Run `scripts/process_wallpaper.py --video 4K_raw.mp4 --loop-crossfade 1.0 --clean-out 4K_wallpaper.mp4 --skip-clean --skip-upscale` for a true seamless 4K loop, verify with `ffprobe` and full `ffmpeg` decode, and clean up all temporary files.
```

---

## macOS Setup

To use `4K_wallpaper.mp4` as a desktop live wallpaper on macOS, remux it losslessly into `.mov` in one second:

```bash
ffmpeg -i 4K_wallpaper.mp4 -c copy -movflags +faststart 4K_wallpaper.mov
```

For hardware-encoded HEVC `.mov`:

```bash
ffmpeg -i 4K_wallpaper.mp4 -c:v hevc_videotoolbox -q:v 65 -tag:v hvc1 -movflags +faststart -an 4K_wallpaper.mov
```

Load `4K_wallpaper.mov` (or `4K_wallpaper.mp4`) into lightweight macOS live wallpaper tools such as **LiveWall**, **VideoPaper**, or **iWall**.

---

## License

Released under the [MIT License](./LICENSE).
