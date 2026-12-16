<div align="center">

# live-wallpaper-skill

**Drop a static image in a folder. Get a 4K looping live wallpaper back.**  
No local GPU. No After Effects. Just an AI agent doing the whole pipeline.

English | [简体中文](./README_CN.md)

[![Release](https://img.shields.io/github/v/release/oVu-Lab/live-wallpaper-skill?style=flat-square)](https://github.com/oVu-Lab/live-wallpaper-skill/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](./LICENSE)
[![Stars](https://img.shields.io/github/stars/oVu-Lab/live-wallpaper-skill?style=flat-square)](https://github.com/oVu-Lab/live-wallpaper-skill/stargazers)

</div>

<table>
  <tr>
    <th width="50%">Static Base Image</th>
    <th width="50%">4K Live Output (Preview GIF)</th>
  </tr>
  <tr>
    <td width="50%"><img src="assets/demo_static.jpg" alt="Static Base Image" width="100%" /></td>
    <td width="50%"><img src="assets/demo_live.gif" alt="4K Seamless Live Output" width="100%" /></td>
  </tr>
</table>

<sub><i>Demo artwork credit: @xiriusmoon (Xirius猫ノ月) · Character: Femme Soûle. Used for non-commercial technical demo only; excluded from MIT License.</i></sub>

---

## Quick Start

Install the skill into your coding agent (Antigravity, Claude Code, Codex, Cursor, etc.):

```bash
npx skills add oVu-Lab/live-wallpaper-skill
```

Drop any `.png` / `.jpg` / `.webp` wallpaper into a folder and tell your agent:

```text
Use the live-wallpaper skill to turn ./wallpaper.png into a 4K live wallpaper.
```

That's it. It handles aspect ratio (`16:9` desktop or `9:16` phone), animation, visual QA, watermark cleanup, free Colab T4 4K upscaling, and loop smoothing on its own.

---

## Why I built this

I tried turning a favorite anime illustration into a 4K desktop wallpaper with raw AI tools. Here's what went wrong:

1. **`veo-lite` melted her eye** every time she blinked, and turned her heterochromia into pink soup.
2. **Floating petals popped out of existence** right before the end frame because start/end-frame locking forces a hard snap back to the original image.
3. **Wine inside the glass either froze completely or sloshed like a washing machine.**
4. **Colab's WebSocket died 8 minutes into 4K upscaling**, leaving a corrupted `.mp4` with no `moov atom`.

Every single one of those headaches is now handled automatically inside [`SKILL.md`](./skills/live-wallpaper/SKILL.md) and two self-contained Python scripts.

---

## How it works

```mermaid
flowchart LR
    A["Static Image<br/>16:9 or 9:16"] --> B["gflow-cli<br/>omni-1.2-flash 720p"]
    B --> C{"1s Visual QA<br/>Eyes · Liquids · Frame"}
    C -- "Glitch / Dead" --> B
    C -- "Clean" --> D["process_wallpaper.py<br/>4-Corner Patch · Slow-Mo · Trim"]
    D --> E["Colab T4 GPU<br/>Streaming 4x Real-ESRGAN"]
    E --> F["1.0s Circular Crossfade<br/>Silent 4K .mp4"]
```

- **Locks the camera, animates what matters** — forces `omni-1.2-flash` at native 720p (never `veo-lite`), puts hard-to-trigger micro-motions (liquids, embers, wings) first in the prompt, and inspects cropped eye/prop frames before spending GPU time.
- **Real motion, never fake warps** — if the AI's liquid physics looks accurate but slightly fast, it runs a single-pass FFmpeg optical-flow slow-mo (`aobmc + bidir + epzs`) instead of distorted shader hacks.
- **Actually smooth loops** — trims the stiff pop-in/out tails and blends a 1.0s circular cosine crossfade at 4K so petals and hair don't teleport at the seam.
- **Free 4K upscaling without WebSocket crashes** — runs `colab_upscale.py` detached on a free Colab T4 GPU, pipes 4K frames straight into FFmpeg (no giant 4K PNG dump on disk, 2–3x faster), polls via HTTP `colab ls`, and auto-tiles on CUDA OOM.
- **Landscape & portrait ready** — auto-outputs `3840×2160` for desktop monitors and `2160×3840` for vertical displays / phones.

---

## Setup (One-Time)

### 1. Local tools
```bash
# macOS
brew install ffmpeg
pip install opencv-python numpy
```

### 2. Google Flow CLI + companion skill (`ffroliva/gflow-cli`)
Drives the 720p animation step. Installing the companion skill too is recommended so your agent knows every `gflow` flag and auth recovery command:

```bash
uv tool install gflow-cli
uvx --from gflow-cli playwright install chromium
npx skills add ffroliva/gflow-cli   # optional companion skill

gflow auth login
gflow auth status
```

### 3. Google Colab CLI (free cloud T4 GPU)
```bash
uv tool install google-colab-cli
```
> **Heads up:** Open [colab.research.google.com](https://colab.research.google.com/) in your browser once, sign in, and accept the Terms of Service first—otherwise CLI session creation fails.

Then verify:
```bash
colab sessions
# or if prompted for auth:
colab --auth=adc sessions
```

---

<details>
<summary><b>Optional: Local GPU fallback (<code>realesrgan-ncnn-vulkan</code>)</b> — offline / Apple Silicon / AMD / NVIDIA</summary>

Don't want to use Colab or out of free GPU quota? Drop `realesrgan-ncnn-vulkan` into `tools/`:

1. Grab the latest build from [xinntao/Real-ESRGAN Releases](https://github.com/xinntao/Real-ESRGAN/releases) (e.g. `realesrgan-ncnn-vulkan-v0.2.0-macos.zip`).
2. Unzip it to `tools/realesrgan-ncnn-vulkan/` so the binary is at `tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan` next to its `models/` folder.
3. On macOS:
   ```bash
   chmod +x tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan
   ```

</details>

<details>
<summary><b>Optional: Power-user prompt template</b> — full manual control over every stage</summary>

```text
Load the live-wallpaper skill, check the base image orientation (16:9 or 9:16), and run the full pipeline:

1. Generate `flow_720p.mp4` via `gflow video i2v` using `--model omni-1.2-flash --resolution 720p --duration 8` (never `veo-lite`). Put hard-to-activate micro-motions (liquids, water, embers, creatures) first in the prompt, lock eye colors during blinking, and keep particles away from the face.
2. Inspect 1s-interval crops (eyes/face, key props, full frame). Reroll at 720p if anything looks dead or glitched. If motion is accurate but slightly fast, slow it down with `--slow-factor 1.5` or `1.6`.
3. Run `scripts/process_wallpaper.py --trim-start 0.5 --trim-end 1.0 --skip-upscale` to clean any corner watermark, strip audio, and export `clean_720p.mp4`.
4. On host permissions, upload `clean_720p.mp4` and `scripts/colab_upscale.py` to a Colab T4 runtime, launch detached (`&& touch /content/DONE`), poll with `colab ls`, download `4K_raw.mp4`, and stop the runtime.
5. Run `scripts/process_wallpaper.py --video 4K_raw.mp4 --loop-crossfade 1.0 --clean-out 4K_wallpaper.mp4 --skip-clean --skip-upscale`, verify 4K decode with `ffprobe` + `ffmpeg`, and clean up temp files.
```

</details>

<details>
<summary><b>macOS desktop setup (<code>.mov</code> remux)</b></summary>

Lossless 1-second remux to `.mov`:
```bash
ffmpeg -i 4K_wallpaper.mp4 -c copy -movflags +faststart 4K_wallpaper.mov
```

Or hardware-encoded HEVC `.mov` (smaller file, low CPU playback):
```bash
ffmpeg -i 4K_wallpaper.mp4 -c:v hevc_videotoolbox -q:v 65 -tag:v hvc1 -movflags +faststart -an 4K_wallpaper.mov
```

Load into **LiveWall**, **VideoPaper**, **iWall**, or **Aerial**.

</details>

<details>
<summary><b>Repo layout</b></summary>

```text
.
├── LICENSE
├── README.md
├── README_CN.md
├── assets/
│   ├── demo_static.jpg
│   └── demo_live.gif
└── skills/
    └── live-wallpaper/
        ├── SKILL.md
        └── scripts/
            ├── colab_upscale.py       # Streaming PyTorch 4x upscaler (landscape & portrait 4K)
            └── process_wallpaper.py   # 4-corner patch, optical-flow slow-mo, trim & circular crossfade
```

</details>

---

If this saved you an evening of fighting video models and FFmpeg flags, a ⭐ star helps others find it. Released under the [MIT License](./LICENSE).
