---
name: live-wallpaper
description: Automatically turn any landscape or portrait static image into a 4K seamless looping live wallpaper (gflow omni-1.2-flash animation + multi-region QA + watermark removal + Colab T4 streaming 4x upscaling + circular crossfade).
---

# 4K Seamless Looping Live Wallpaper Pipeline

Detect the base image (`.png`/`.jpg`/`.jpeg`/`.webp`) in the target directory and execute the following steps sequentially, reporting brief progress after each step:

## 0. Preflight & Orientation Detection
- Check image dimensions first:
  - **Landscape (`width >= height`)**: use `--aspect 16:9` in `gflow` and target `3840×2160` 4K.
  - **Portrait (`height > width`)**: use `--aspect 9:16` in `gflow` and target `2160×3840` 4K.
- Verify Flow session once via `gflow auth status` (if expired, run `gflow auth renew`; if revoked, ask the user to sign in with `gflow auth login`).
- **Concurrency rule**: Never launch two `gflow` commands in parallel on the same profile (causes Chromium profile-lock crashes / `BrowserSessionClosedError`).

## 1. Generate 720p Looping Motion (`gflow-cli`)
- Visually inspect the base image for animatable elements (eyes, hair, fabric, wings/creatures, contained liquids/water, flames/lighting, background particles).
- **Model & command**: Set the base image as both `--initial-frame` and `--end-frame`, forcing native 720p output to `flow_720p.mp4` (disable cloud upscaling):
  - **Always use `--model omni-1.2-flash --resolution 720p --duration 8`** (or `--duration 10` for slower pacing).
  - **Never use `veo-lite`** (causes eye melting, facial distortion, and foreground pixel smears).
  - **Avoid `gflow video edit`** on migrated `flow.google.com` hosts (prone to hanging indefinitely after `model_picker_absent_after_attach`); iterate with `gflow video i2v` instead.
- **Hung/pending recovery**: If `gflow video i2v` stalls past ~4 min, stop it and check `gflow data media <MEDIA_ID> --check -o json` before retrying—if Flow already finished rendering, retrieve it with `gflow download` instead of spending extra credits.
- **Prompt template**:
  `Strictly locked-off static camera, zero camera movement, zero pan, zero zoom. Seamless looping live wallpaper animation preserving the exact artwork, steady continuous rhythmic motion: <ordered motion clauses>.`
- **Motion Quality & Artifact Prevention Rules**:
  - **Prompt clause ordering**: Video models weight earlier clauses much more heavily. Put **hard-to-activate micro-motions** (contained liquids, water ripples, subtle embers, secondary creatures) **first** in the motion list, before hair/fabric/particles.
  - **Positive cadence wording, no negative suppressors**: `omni-1.2-flash` freezes secondary elements if over-dampened. Use steady positive cadence (`steady continuous rhythmic motion`, `flowing continuously`, `visibly sloshing and swaying gently back and forth`). Avoid stacking weak dampeners (`very slow`, `faint`, `a few`) or negative suppressors (`without warping or splashing`).
  - **Clean eye blinking & heterochromia protection**: For characters, include `calm natural eye blinking strictly preserving exact eye shape and colors (<explicitly name asymmetric/heterochromia eye colors if present>, zero color shifting)`.
  - **Keep particles away from faces**: Prompt petals, snow, feathers, or sparks `drifting steadily along the outer background edges away from the face` to avoid pixel smears across skin/eyes.
  - **Slow down accurate-but-fast native motion via single-pass optical flow**: Never apply fake 2D sine-wave warping or local mask speed hacks to liquids. If Flow generates physically accurate motion that is slightly too fast, slow the entire 720p clip down in a single pass with `scripts/process_wallpaper.py --slow-factor 1.5` (or `1.6`) before 4K upscaling.
- **Multi-Region Visual QA (Mandatory Before 4K)**:
  - Extract frames every 1s (`0s` to end) and visually inspect cropped grids of: (1) eyes/face (clean blink recovery, zero pupil melting or color drift), (2) liquids/key props (real internal motion—never trust raw ROI pixel-diff MAD alone, as passing wings/petals cause false positives), and (3) full frames (locked camera, lively secondary motion).
  - AI video diffusion is stochastic—never spend Colab GPU time on a dead, erratic, or glitched 720p clip. Reroll at 720p until QA passes.

## 2. Watermark Removal, Trim & Seamless Prep (`scripts/process_wallpaper.py`)
- Run `scripts/process_wallpaper.py --skip-upscale` to detect/repair static corner watermarks (all 4 corners), strip ambient audio (`-an`), optionally apply single-pass optical-flow slow-mo (`--slow-factor`), and trim Flow's stiff pop-in/out heads and tails (`--trim-start 0.5 --trim-end 1.0`) where spawned particles abruptly appear/vanish:
  `python3 scripts/process_wallpaper.py --video <flow_720p.mp4> --ref <base_image> --clean-out <clean_720p.mp4> --trim-start 0.5 --trim-end 1.0 --skip-upscale`
- If a static corner watermark is detected, it repairs every affected corner with aspect-matched reference alignment, MAD-robust border color matching, and Gaussian feathering; otherwise it copies/trims cleanly without touching animated corners.

## 3. 4x Upscaling to 4K (Colab T4 GPU First, Local Fallback)
- **Host Permission**: Execute all `colab` commands with **host** permissions (never inside a sandbox).
- **Check Connection**: Run `colab sessions` on the host (fall back to `colab --auth=adc sessions` if unauthenticated).
- **Option A (Colab Cloud — WebSocket-Safe Detached Execution)**:
  - Provision a T4 GPU runtime (`colab new -s <session> --gpu T4`), upload `clean_720p.mp4` and `scripts/colab_upscale.py` to `/content/`.
  - Launch `colab_upscale.py` **detached** so long `colab exec` WebSocket disconnects never kill upscaling mid-run (note: `colab_upscale.py` streams directly to FFmpeg with zero disk-frame buildup, auto-detects landscape/portrait 4K, and auto-tiles on CUDA OOM):
    `printf 'import subprocess\nsubprocess.Popen("python3 -u /content/colab_upscale.py --input /content/clean_720p.mp4 --output /content/4K_raw.mp4 --model <realesr-animevideov3 | realesrgan-x4plus> > /content/upscale.log 2>&1 && touch /content/DONE", shell=True)\n' | colab exec -s <session> --timeout 60`
  - Poll completion via HTTP **`colab ls -s <session> /content`** until `DONE` appears (never poll via `colab exec`, which can hang on WebSocket reconnects).
  - Download `/content/4K_raw.mp4` to the base image directory, verify it decodes cleanly, and immediately run `colab stop -s <session>`.
- **Option B (Local Fallback)**: Only when Colab quota is unavailable or connection fails, run `scripts/process_wallpaper.py` with host permissions (using local `tools/realesrgan-ncnn-vulkan`) for 4x upscaling.

## 4. 4K Seamless Crossfade, Verification & Cleanup
- Apply a **1.0s circular cosine crossfade** at 4K (`--loop-crossfade 1.0`) to eliminate any remaining loop seam stiffness:
  `python3 scripts/process_wallpaper.py --video <4K_raw.mp4> --loop-crossfade 1.0 --clean-out <4K_wallpaper.mp4> --skip-clean --skip-upscale`
- Verify `4K_wallpaper.mp4` with both `ffprobe` (`3840×2160` landscape or `2160×3840` portrait, `h264`, `yuv420p`) and full-stream decode (`ffmpeg -v error -i <4K_wallpaper.mp4> -f null -`) for zero errors (`moov atom` intact) BEFORE deleting intermediates.
- Clean up `tmp/`, `flow_720p*.mp4`, `clean_720p*.mp4`, and `4K_raw.mp4` (**never delete `tools/`, `scripts/`, or the original base image**).
- Ensure the Colab runtime is stopped (`colab sessions` shows no stray sessions).

Always report progress in the user's conversation language.
