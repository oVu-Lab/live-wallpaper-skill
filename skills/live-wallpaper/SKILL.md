---
name: live-wallpaper
description: Automatically turn a static image into a 4K seamless looping live wallpaper (gflow animation + watermark removal + Colab T4 upscaling).
---

# 4K Seamless Looping Live Wallpaper Pipeline

Detect the base image (`.png`/`.jpg`/`.jpeg`/`.webp`) in the target directory and run the following steps sequentially, reporting brief progress after each step:

## 1. Generate 720p Looping Motion (`gflow-cli`)
- Visually inspect the base image for animatable elements (eyes, wings, hair strands, fabric hem, particles/lighting).
- Set the base image as both Start Frame and End Frame, forcing native 720p output as `flow_720p.mp4` (disable cloud upscaling). Prefer `--model omni-1.2-flash --resolution 720p` over `veo-lite` for detailed anime linework and faces to avoid distortion.
- Prompt template:
  `Strictly locked-off static camera, zero camera movement, zero pan, zero zoom. Seamless looping live wallpaper animation preserving the exact artwork, subtle natural motion: <insert specific local micro-motion details>.`
- **Artifact Prevention Rules**:
  - **Protect small/stylized/occluded eyes**: Never force `eye blinking` on small, asymmetric, or hair-occluded anime eyes; low-res pupils melt when reopening. Instead, append: `Keep face, eyes, and expression completely steady and crisp without blinking or morphing.`
  - **Keep the face clear of foreground particles**: Avoid loose petals, feathers, or particles crossing the foreground/face, which smear into pixel artifacts at 720p. Confine motion to hair tips, fabric hems, contained liquids, and ambient lighting.
- **Defect & Motion Self-Check**: Extract frames every 1s (0s to end) and inspect both full frames and a zoomed crop of the face/eyes. Verify visible motion AND zero eye/face melting or stray pixel smears over the face before proceeding; if any artifact or zero motion appears, adjust the prompt/model and retry once.

## 2. Watermark Detection & Removal (`scripts/process_wallpaper.py`)
- Run `scripts/process_wallpaper.py` (with `--skip-upscale`) to compare the four corners of `flow_720p.mp4` against the base image:
  `python3 scripts/process_wallpaper.py --video <flow_720p.mp4> --ref <base_image> --clean-out <clean_720p.mp4> --skip-upscale`
- If a watermark is detected, scale the base image, match colors, and patch with a Gaussian-feathered mask to export `clean_720p.mp4`; otherwise copy the stream losslessly as `clean_720p.mp4`.

## 3. 4x Upscaling to 4K (Colab T4 GPU First, Local Fallback)
- **Host Permission**: Execute all `colab` commands with **host** permissions (never inside a sandbox).
- **Check Connection**: Run `colab sessions` on the host (fall back to `colab --auth=adc sessions` if unauthenticated).
- **Option A (Colab Cloud)**: Provision a T4 GPU runtime, upload `clean_720p.mp4` and `scripts/colab_upscale.py` to `/content/`, set `colab exec` timeout >600s, and run:
  `python3 /content/colab_upscale.py --input /content/clean_720p.mp4 --output /content/4K_wallpaper.mp4 --model <realesr-animevideov3 for anime | realesrgan-x4plus for photorealistic>`
  Download `4K_wallpaper.mp4` back to the base image directory once finished.
- **Option B (Local Fallback)**: Only when Colab quota is insufficient or connection fails, run `scripts/process_wallpaper.py` with host permissions (using local `tools/realesrgan-ncnn-vulkan`) for frame extraction, 4x upscaling, and H.264 `yuv420p` (CRF 16) encoding.

## 4. Verification & Cleanup
- Verify `4K_wallpaper.mp4` is 3840×2160 with zero decode errors using `ffprobe`.
- Remove temporary frames in `tmp/`, `flow_720p.mp4`, and `clean_720p.mp4` (**never delete `tools/`, `scripts/`, or the original base image**).
- Stop and release the Colab runtime to save GPU quota.

Always report progress in the user's conversation language.
