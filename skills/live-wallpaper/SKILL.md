---
name: live-wallpaper
description: Automatically turn a static image into a 4K seamless looping live wallpaper (gflow animation + watermark removal + Colab T4 upscaling).
---

# 4K Seamless Looping Live Wallpaper Pipeline

Detect the base image (`.png`/`.jpg`/`.jpeg`/`.webp`) in the target directory and run the following steps sequentially, reporting brief progress after each step:

## 1. Generate 720p Looping Motion (`gflow-cli`)
- Visually inspect the base image for animatable elements (eyes, wings, hair strands, fabric hem, liquids, particles/lighting).
- Set the base image as both Start Frame and End Frame, forcing native 720p output as `flow_720p.mp4` (disable cloud upscaling). **Always use `--model omni-1.2-flash --resolution 720p --duration 8`** (never use `veo-lite`, which causes severe eye/face/pixel artifacts; 8s duration prevents rushed motion).
- Prompt template:
  `Strictly locked-off static camera, zero camera movement, zero pan, zero zoom. Seamless looping live wallpaper animation preserving the exact artwork, rich lively natural motion: <insert vivid local motion details>.`
- **Omni Motion, Loop & Artifact Prevention Rules**:
  - **Avoid overly conservative dampeners on Omni**: `omni-1.2-flash` tends to freeze secondary elements if over-dampened. Use active, steady cadence wording (`steady continuous rhythmic motion throughout the entire clip`, `flowing continuously`, `smoothly and rhythmically flapping`) for hair, clothing, creatures, and background particles—avoid stacking weak modifiers like `very slow`, `faint`, or `a few`.
  - **Liquid calibration & prompt ordering**: Video models weight earlier motion clauses much more heavily. Put hard-to-activate elements (like wine/liquids in glasses or bottles) **first** in the motion list using concrete positive wording (`visibly sloshing and swaying gently back and forth with natural liquid surface ripples`), and avoid negative suppressors (`without warping or splashing`) which cause Omni to freeze the liquid. If native AI liquid motion is physically accurate but slightly too fast, slow the whole 720p clip down cleanly in a single pass via FFmpeg motion-compensated interpolation (`setpts=1.6*PTS,minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:me=epzs:mb_size=16:search_param=32:vsbmc=1:scd=fdiff`) before 4K upscaling rather than applying fake pixel-warp shaders.
  - **Clean eye blinking & heterochromia protection**: Include `calm natural eye blinking strictly preserving heterochromia eye colors (<specify each eye's exact color>, zero color shifting)`. Always check eye crops during blinks; if eye colors bleed or swap, reroll or lock eye LAB chroma (`a, b`) while keeping lightness (`L`).
  - **True seamless looping (fix end-frame particle vanishing)**: Locking Start Frame and End Frame often causes Flow to abruptly fade out or delete spawned particles right before the end frame. Trim the stiff head/tail (~0.5s start, ~1.0s end) and apply a **1.0s circular cosine crossfade** (blending tail into head) for a genuine seamless loop.
  - **Keep particles away from the face**: Prompt `rose petals/feathers drifting steadily across the outer background edges away from the face` so foreground particles do not smear across facial features.
  - **Reroll before upscaling**: AI video diffusion is stochastic—never send a 720p clip to Colab 4K if liquid motion, blinking cadence, or creature movement looks dead, erratic, or glitched. Reroll at 720p first until the multi-region QA passes.
- **Multi-Region QA Self-Check**: Extract frames every 1s (0s to end) and inspect: (1) a tight crop of both eyes to confirm blinking recovers cleanly with **zero pupil melting or eye color drift**, (2) crops of liquids/key props for calm, visible, non-splashy motion, and (3) full frames + loop seam for steady peripheral and creature movement without abrupt particle disappearance.

## 2. Watermark Detection & Removal (`scripts/process_wallpaper.py`)
- Run `scripts/process_wallpaper.py` (with `--skip-upscale`) to compare the four corners of `flow_720p.mp4` against the base image:
  `python3 scripts/process_wallpaper.py --video <flow_720p.mp4> --ref <base_image> --clean-out <clean_720p.mp4> --skip-upscale`
- If a watermark is detected, scale the base image, match colors, and patch with a Gaussian-feathered mask to export `clean_720p.mp4`; otherwise copy the stream losslessly as `clean_720p.mp4`.

## 3. 4x Upscaling to 4K (Colab T4 GPU First, Local Fallback)
- **Host Permission**: Execute all `colab` commands with **host** permissions (never inside a sandbox).
- **Check Connection**: Run `colab sessions` on the host (fall back to `colab --auth=adc sessions` if unauthenticated).
- **Option A (Colab Cloud)**: Provision a T4 GPU runtime, upload `clean_720p.mp4` and `scripts/colab_upscale.py` to `/content/`. To prevent long `colab exec` WebSocket disconnects from killing upscaling mid-run, launch `colab_upscale.py` detached (`subprocess.Popen("python3 -u /content/colab_upscale.py --input /content/clean_720p.mp4 --output /content/4K_wallpaper.mp4 --model <realesr-animevideov3 | realesrgan-x4plus> > /content/upscale.log 2>&1 && touch /content/DONE", shell=True)`) and poll completion via HTTP `colab ls -s <session> /content` until `DONE` appears. Then download `4K_wallpaper.mp4` back to the base image directory.
- **Option B (Local Fallback)**: Only when Colab quota is insufficient or connection fails, run `scripts/process_wallpaper.py` with host permissions (using local `tools/realesrgan-ncnn-vulkan`) for frame extraction, 4x upscaling, and H.264 `yuv420p` (CRF 16) encoding.

## 4. Verification & Cleanup
- Verify `4K_wallpaper.mp4` is 3840×2160 with zero decode errors using `ffprobe`.
- Remove temporary frames in `tmp/`, `flow_720p.mp4`, and `clean_720p.mp4` (**never delete `tools/`, `scripts/`, or the original base image**).
- Stop and release the Colab runtime to save GPU quota.

Always report progress in the user's conversation language.
