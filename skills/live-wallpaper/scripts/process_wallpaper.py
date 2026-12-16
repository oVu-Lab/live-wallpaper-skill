#!/usr/bin/env python3
"""Clean watermark patch (OpenCV + FFmpeg) and 4K AI upscaling pipeline for locked-camera live wallpapers."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def probe_video(video_path: Path) -> dict:
    """Return video stream metadata (width, height, fps, nb_frames, has_audio) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    data = json.loads(raw)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {video_path}")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    num, den = (int(x) for x in v_stream.get("r_frame_rate", "24/1").split("/"))
    fps = num / den if den else 24.0
    nb_frames = int(v_stream.get("nb_frames") or 0)
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "fps_str": v_stream.get("r_frame_rate", "24/1"),
        "fps": fps,
        "nb_frames": nb_frames,
        "has_audio": a_stream is not None,
    }


def align_reference(ref_bgr: np.ndarray, sample_frame: np.ndarray, max_shift: int = 12) -> tuple[np.ndarray, tuple[int, int]]:
    """Find best integer pixel shift (dx, dy) between resized reference and video frame."""
    h, w = sample_frame.shape[:2]
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    frm_gray = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Use inner 70% template so corner logos or edge borders do not bias alignment
    y1, y2 = int(h * 0.15), int(h * 0.85)
    x1, x2 = int(w * 0.15), int(w * 0.85)
    template = ref_gray[y1:y2, x1:x2]
    search = frm_gray[max(0, y1 - max_shift) : min(h, y2 + max_shift), max(0, x1 - max_shift) : min(w, x2 + max_shift)]

    res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    dx = (max_loc[0] + max(0, x1 - max_shift)) - x1
    dy = (max_loc[1] + max(0, y1 - max_shift)) - y1

    if dx == 0 and dy == 0:
        return ref_bgr, (0, 0)

    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(ref_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return shifted, (int(dx), int(dy))


def sample_video_frames(video_path: Path, total_frames: int, num_samples: int = 24) -> list[np.ndarray]:
    """Sample evenly spaced BGR frames from the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    if total_frames <= 0:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 240)

    indices = np.linspace(0, max(0, total_frames - 1), min(num_samples, max(1, total_frames)), dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError("Could not read any frames from video")
    return frames


def detect_corner_watermarks(
    frames: list[np.ndarray],
    ref_bgr: np.ndarray,
    std_thresh: float = 6.5,
    diff_thresh: float = 24.0,
) -> list[tuple[int, int, int, int]]:
    """
    Detect static corner watermarks by comparing the temporal median frame against the clean reference.
    Scans all four corners (bottom-right, bottom-left, top-right, top-left) and returns all detected boxes.
    """
    stack = np.stack(frames, axis=0).astype(np.float32)
    med = np.median(stack, axis=0)
    std = np.std(stack, axis=0).mean(axis=2)
    diff = np.abs(med - ref_bgr.astype(np.float32)).mean(axis=2)

    h, w = ref_bgr.shape[:2]
    cw, ch = int(w * 0.28), int(h * 0.22)
    corners = [
        ("bottom-right", (w - cw, h - ch, w, h)),
        ("bottom-left", (0, h - ch, cw, h)),
        ("top-right", (w - cw, 0, w, ch)),
        ("top-left", (0, 0, cw, ch)),
    ]

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    detected: list[tuple[int, int, int, int]] = []

    for name, (cx1, cy1, cx2, cy2) in corners:
        c_diff = diff[cy1:cy2, cx1:cx2]
        c_std = std[cy1:cy2, cx1:cx2]
        raw_mask = ((c_diff > diff_thresh) & (c_std < std_thresh)).astype(np.uint8) * 255

        # Remove 1px edge/compression speckles, then bridge adjacent watermark glyphs (e.g. "Veo")
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_open)
        grouped = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        candidates = []
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            # Watermark glyphs/logos occupy a compact box, not thin full-corner lines
            fill_ratio = area / max(1, bw * bh)
            if area >= 80 and bw >= 18 and bh >= 10 and bw <= cw * 0.85 and bh <= ch * 0.75 and fill_ratio >= 0.22:
                candidates.append((x, y, x + bw, y + bh, area))

        if candidates:
            x1 = min(c[0] for c in candidates) + cx1
            y1 = min(c[1] for c in candidates) + cy1
            x2 = max(c[2] for c in candidates) + cx1
            y2 = max(c[3] for c in candidates) + cy1
            total_area = sum(c[4] for c in candidates)
            print(
                f"[Watermark Detector] Detected static watermark in {name}: "
                f"bbox=({x1}, {y1}, {x2}, {y2}), area={total_area}px"
            )
            detected.append((x1, y1, x2, y2))
        else:
            print(
                f"[Watermark Detector] {name}: no compact static watermark found "
                f"(static diff px={int((raw_mask > 0).sum())}, grouped components={num_labels - 1})"
            )

    return detected


def compute_border_color_match(
    frame_roi: np.ndarray,
    ref_roi: np.ndarray,
    ring_mask: np.ndarray,
) -> np.ndarray:
    """
    Match luminance and color of ref_roi to frame_roi using robust statistics
    sampled from the un-watermarked border ring around the watermark patch.
    """
    ring_bool = ring_mask > 0
    if int(ring_bool.sum()) < 25:
        return ref_roi

    f_pts = frame_roi[ring_bool].astype(np.float32)
    r_pts = ref_roi[ring_bool].astype(np.float32)

    # Reject dynamic moving-object outliers (e.g. falling petals) via MAD on pixel residuals
    resid = np.abs(f_pts - r_pts).mean(axis=1)
    med_res = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med_res))) + 1e-3
    inliers = resid <= (med_res + 2.5 * 1.4826 * mad)
    if int(inliers.sum()) >= 20:
        f_pts = f_pts[inliers]
        r_pts = r_pts[inliers]

    matched = ref_roi.astype(np.float32).copy()
    for ch in range(3):
        r_mean = float(np.mean(r_pts[:, ch]))
        f_mean = float(np.mean(f_pts[:, ch]))
        r_std = float(np.std(r_pts[:, ch]))
        f_std = float(np.std(f_pts[:, ch]))

        if r_std > 4.0 and f_std > 4.0:
            gain = float(np.clip(f_std / r_std, 0.75, 1.33))
            matched[:, :, ch] = (matched[:, :, ch] - r_mean) * gain + f_mean
        else:
            bias = float(np.clip(f_mean - r_mean, -35.0, 35.0))
            matched[:, :, ch] = matched[:, :, ch] + bias

    return np.clip(matched, 0, 255).astype(np.uint8)


def build_feathered_mask(
    roi_h: int,
    roi_w: int,
    inner_rect: tuple[int, int, int, int],
    feather_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create:
    1) Gaussian-feathered blend alpha mask (H, W, 1) in [0, 1]
    2) Border ring mask (H, W) outside the feathered patch for color matching.
    """
    ix1, iy1, ix2, iy2 = inner_rect
    core = np.zeros((roi_h, roi_w), dtype=np.float32)
    core[iy1:iy2, ix1:ix2] = 1.0

    # Dilate slightly so watermark anti-aliased edges sit fully inside alpha ~ 1.0
    pad_k = max(3, feather_px // 2)
    dilated = cv2.dilate(core, np.ones((pad_k, pad_k), np.uint8))

    ksize = max(3, (feather_px * 2) | 1)
    sigma = max(1.5, feather_px * 0.45)
    alpha = cv2.GaussianBlur(dilated, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    # Normalize core center back to 1.0 while keeping soft outer falloff
    alpha = np.clip(alpha / max(1e-5, float(alpha[iy1:iy2, ix1:ix2].mean() if ix2 > ix1 and iy2 > iy1 else 1.0)), 0.0, 1.0)
    alpha[iy1:iy2, ix1:ix2] = 1.0

    ring_mask = (alpha < 0.05).astype(np.uint8)
    return alpha[:, :, None], ring_mask


def center_crop_to_aspect(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center-crop image to match target aspect ratio before resizing so corners align with Flow output."""
    ih, iw = img.shape[:2]
    src_ar = iw / max(1, ih)
    dst_ar = target_w / max(1, target_h)
    if abs(src_ar - dst_ar) < 1e-3:
        return img
    if src_ar > dst_ar:
        new_w = max(1, int(round(ih * dst_ar)))
        x0 = (iw - new_w) // 2
        return img[:, x0 : x0 + new_w]
    new_h = max(1, int(round(iw / dst_ar)))
    y0 = (ih - new_h) // 2
    return img[y0 : y0 + new_h, :]


def run_clean_base_patch(
    video_path: Path,
    ref_path: Path,
    out_path: Path,
    patch_box: Optional[tuple[int, int, int, int]] = None,
    crf: int = 12,
    feather_px: int = 14,
    ring_px: int = 18,
    keep_audio: bool = False,
) -> bool:
    """
    Step 1: Detect all static corner watermarks, align aspect-matched reference, match border color/luminance,
    apply Gaussian-feathered patches per frame, and output clean 720p MP4.
    Returns True if patching was applied, False if video was already clean.
    """
    info = probe_video(video_path)
    w, h = info["width"], info["height"]
    print(f"[Step 1] Video: {video_path.name} ({w}x{h}, {info['fps']:.3f} fps, {info['nb_frames']} frames, audio={info['has_audio']})")

    ref_raw = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
    if ref_raw is None:
        raise RuntimeError(f"Failed to read reference image: {ref_path}")

    ref_cropped = center_crop_to_aspect(ref_raw, w, h)
    interp = cv2.INTER_AREA if (ref_cropped.shape[1] >= w and ref_cropped.shape[0] >= h) else cv2.INTER_LANCZOS4
    ref_resized = cv2.resize(ref_cropped, (w, h), interpolation=interp)

    samples = sample_video_frames(video_path, info["nb_frames"], num_samples=24)
    ref_aligned, shift = align_reference(ref_resized, samples[0])
    print(f"[Step 1] Reference aligned to video resolution {w}x{h} with shift dx={shift[0]}, dy={shift[1]}")

    boxes = [patch_box] if patch_box is not None else detect_corner_watermarks(samples, ref_aligned)

    if not boxes:
        print("[Step 1] No static watermark detected in any corner. Copying stream losslessly without altering animated corners.")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-c:v", "copy"]
        cmd += (["-c:a", "copy"] if (keep_audio and info["has_audio"]) else ["-an"])
        cmd += ["-movflags", "+faststart", str(out_path)]
        subprocess.check_call(cmd)
        return False

    margin = feather_px + ring_px
    patch_specs = []
    for x1, y1, x2, y2 in boxes:
        rx1 = max(0, x1 - margin)
        ry1 = max(0, y1 - margin)
        rx2 = min(w, x2 + margin)
        ry2 = min(h, y2 + margin)
        roi_w, roi_h = rx2 - rx1, ry2 - ry1
        inner_rect = (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1)
        alpha, ring_mask = build_feathered_mask(roi_h, roi_w, inner_rect, feather_px=feather_px)
        ref_roi = ref_aligned[ry1:ry2, rx1:rx2]
        patch_specs.append((rx1, ry1, rx2, ry2, alpha, ring_mask, ref_roi))
        print(f"[Step 1] Patching region ({x1}, {y1}, {x2}, {y2}) with ROI ({rx1}, {ry1}, {rx2}, {ry2}), feather={feather_px}px")

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        info["fps_str"],
        "-i",
        "-",
    ]
    if keep_audio and info["has_audio"]:
        ffmpeg_cmd += ["-i", str(video_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    else:
        ffmpeg_cmd += ["-map", "0:v:0", "-an"]
    ffmpeg_cmd += [
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "slow",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    cap = cv2.VideoCapture(str(video_path))
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for rx1, ry1, rx2, ry2, alpha, ring_mask, ref_roi in patch_specs:
                frame_roi = frame[ry1:ry2, rx1:rx2]
                matched_ref = compute_border_color_match(frame_roi, ref_roi, ring_mask)
                blended = (alpha * matched_ref.astype(np.float32) + (1.0 - alpha) * frame_roi.astype(np.float32)).astype(np.uint8)
                frame[ry1:ry2, rx1:rx2] = blended
            proc.stdin.write(frame.tobytes())
            frame_idx += 1
    finally:
        cap.release()
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed with exit code {ret}")

    print(f"[Step 1] Wrote {frame_idx} cleaned frames to {out_path}")
    return True


def run_slow_and_trim(
    src_video: Path,
    out_video: Path,
    slow_factor: float = 1.0,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
    crf: int = 12,
    keep_audio: bool = False,
) -> None:
    """Apply optional single-pass optical-flow slow-motion and head/tail trimming via FFmpeg."""
    info = probe_video(src_video)
    fps = info["fps"]
    vf_parts = []
    if slow_factor > 1.0 + 1e-3:
        vf_parts.append(
            f"setpts={slow_factor:.4f}*PTS,"
            f"minterpolate=fps={int(round(fps))}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:me=epzs:mb_size=16:search_param=32:vsbmc=1:scd=fdiff"
        )
    if trim_start > 0.0 or trim_end > 0.0:
        cap = cv2.VideoCapture(str(src_video))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or info["nb_frames"])
        cap.release()
        eff_total = int(round(n_frames * max(1.0, slow_factor)))
        start_f = max(0, int(round(trim_start * fps)))
        end_f = max(start_f + 24, eff_total - int(round(trim_end * fps)))
        vf_parts.append(f"trim=start_frame={start_f}:end_frame={end_f},setpts=PTS-STARTPTS")

    if not vf_parts:
        if src_video.resolve() != out_video.resolve():
            shutil.copy2(src_video, out_video)
        return

    print(f"[Prep] Applying filters: {'; '.join(vf_parts)}")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src_video),
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium",
        "-movflags", "+faststart",
    ]
    cmd += (["-c:a", "copy"] if (keep_audio and info["has_audio"] and slow_factor <= 1.0 + 1e-3) else ["-an"])
    cmd.append(str(out_video))
    subprocess.check_call(cmd)


def run_circular_crossfade(
    src_video: Path,
    out_video: Path,
    overlap_sec: float = 1.0,
    crf: int = 16,
) -> None:
    """Create a seamless circular loop by cosine-blending the tail overlap onto the head."""
    info = probe_video(src_video)
    fps = info["fps"]
    w, h = info["width"], info["height"]
    cap = cv2.VideoCapture(str(src_video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or info["nb_frames"])
    overlap = max(2, int(round(overlap_sec * fps)))
    if total <= overlap * 2:
        cap.release()
        raise RuntimeError(f"Video too short ({total} frames) for {overlap_sec}s ({overlap} frames) circular crossfade")

    loop_n = total - overlap
    head_frames = []
    for _ in range(overlap):
        ok, f = cap.read()
        if not ok:
            break
        head_frames.append(f)

    cap.set(cv2.CAP_PROP_POS_FRAMES, loop_n)
    tail_frames = []
    for _ in range(overlap):
        ok, f = cap.read()
        if not ok:
            break
        tail_frames.append(f)

    actual_overlap = min(len(head_frames), len(tail_frames))
    print(f"[Crossfade] Blending {actual_overlap} overlap frames ({actual_overlap / fps:.2f}s) -> {loop_n} loop frames ({loop_n / fps:.2f}s)")

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", info["fps_str"],
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium",
        "-profile:v", "high", "-level:v", "5.1",
        "-movflags", "+faststart", "-an",
        str(out_video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(actual_overlap):
            w_head = 0.5 * (1.0 - math.cos(math.pi * (i + 0.5) / actual_overlap))
            blended = cv2.addWeighted(tail_frames[i], 1.0 - w_head, head_frames[i], w_head, 0.0)
            proc.stdin.write(blended.tobytes())

        cap.set(cv2.CAP_PROP_POS_FRAMES, actual_overlap)
        for _ in range(actual_overlap, loop_n):
            ok, f = cap.read()
            if not ok:
                break
            proc.stdin.write(f.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg crossfade failed with exit code {ret}")
    print(f"[Crossfade] Wrote seamless loop to {out_video}")


def run_upscale_4k(
    clean_video: Path,
    upscaled_out: Path,
    realesrgan_bin: Path,
    model_name: str = "realesr-animevideov3",
    scale: int = 3,
    crf: int = 16,
    keep_temp: bool = False,
) -> None:
    """
    Step 2: Extract frames, run Real-ESRGAN ncnn Vulkan on Apple M1 GPU,
    and assemble the final 4K (3840x2160) MP4 preserving audio.
    """
    if not realesrgan_bin.exists():
        raise FileNotFoundError(f"realesrgan-ncnn-vulkan not found at {realesrgan_bin}")

    model_dir = realesrgan_bin.parent / "models"
    info = probe_video(clean_video)
    is_portrait = info["height"] > info["width"]
    target_w, target_h = (2160, 3840) if is_portrait else (3840, 2160)
    print(f"[Step 2] Upscaling {clean_video.name} -> {target_w}x{target_h} (portrait={is_portrait}) using {model_name} (x{scale})")

    work_dir = Path(tempfile.mkdtemp(prefix="esrgan_4k_", dir=str(clean_video.parent)))
    in_dir = work_dir / "in_frames"
    out_dir = work_dir / "out_frames"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        print("[Step 2] Extracting frames with FFmpeg...")
        extract_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(clean_video),
            "-fps_mode",
            "passthrough",
            str(in_dir / "frame_%06d.png"),
        ]
        subprocess.check_call(extract_cmd)
        frame_files = sorted(in_dir.glob("frame_*.png"))
        print(f"[Step 2] Extracted {len(frame_files)} frames. Running realesrgan-ncnn-vulkan...")

        esrgan_cmd = [
            str(realesrgan_bin),
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "-m",
            str(model_dir),
            "-n",
            model_name,
            "-s",
            str(scale),
            "-f",
            "png",
            "-j",
            "2:2:2",
        ]
        subprocess.check_call(esrgan_cmd)

        # Remove input frames immediately to keep disk footprint minimal
        if not keep_temp:
            shutil.rmtree(in_dir, ignore_errors=True)

        print("[Step 2] Encoding 4K MP4 with FFmpeg (libx264)...")
        vf_filters = []
        if info["width"] * scale != target_w or info["height"] * scale != target_h:
            vf_filters.append(f"scale={target_w}:{target_h}:flags=lanczos")

        encode_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            info["fps_str"],
            "-i",
            str(out_dir / "frame_%06d.png"),
            "-i",
            str(clean_video),
            "-map",
            "0:v:0",
        ]
        if info["has_audio"]:
            encode_cmd += ["-map", "1:a:0", "-c:a", "copy"]
        if vf_filters:
            encode_cmd += ["-vf", ",".join(vf_filters)]
        encode_cmd += [
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "slow",
            "-profile:v",
            "high",
            "-level:v",
            "5.1",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-shortest",
            str(upscaled_out),
        ]
        subprocess.check_call(encode_cmd)
        print(f"[Step 2] Finished 4K video: {upscaled_out}")
    finally:
        if not keep_temp:
            shutil.rmtree(work_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean corner watermarks, prep seamless loops, and upscale live wallpapers to 4K.")
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument("--ref", type=Path, default=None, help="Clean reference base image path (required unless --skip-clean)")
    parser.add_argument("--clean-out", type=Path, default=Path("clean_720p.mp4"))
    parser.add_argument("--upscaled-out", type=Path, default=Path("4K_wallpaper.mp4"))
    parser.add_argument(
        "--realesrgan",
        type=Path,
        default=Path("tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan"),
    )
    parser.add_argument(
        "--model",
        default="realesr-animevideov3",
        choices=["realesr-animevideov3", "realesrgan-x4plus-anime", "realesrgan-x4plus"],
    )
    parser.add_argument("--scale", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--patch-box", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=None)
    parser.add_argument("--slow-factor", type=float, default=1.0, help="Single-pass optical-flow slow-mo factor (e.g. 1.6 for 0.625x)")
    parser.add_argument("--trim-start", type=float, default=0.0, help="Seconds to trim from the start")
    parser.add_argument("--trim-end", type=float, default=0.0, help="Seconds to trim from the end")
    parser.add_argument("--loop-crossfade", type=float, default=0.0, help="Seconds of circular cosine crossfade (e.g. 1.0)")
    parser.add_argument("--keep-audio", action="store_true", help="Preserve audio track (default: strip audio)")
    parser.add_argument("--crf-clean", type=int, default=12)
    parser.add_argument("--crf-4k", type=int, default=16)
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--skip-upscale", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    current_video = args.video

    if not args.skip_clean:
        if args.ref is None:
            raise ValueError("--ref is required unless --skip-clean is set")
        patch_box = tuple(args.patch_box) if args.patch_box else None
        needs_prep = args.slow_factor > 1.0 + 1e-3 or args.trim_start > 0.0 or args.trim_end > 0.0
        clean_target = args.clean_out.with_suffix(".pre_prep.mp4") if needs_prep else args.clean_out
        run_clean_base_patch(
            video_path=current_video,
            ref_path=args.ref,
            out_path=clean_target,
            patch_box=patch_box,
            crf=args.crf_clean,
            keep_audio=args.keep_audio,
        )
        if needs_prep:
            try:
                run_slow_and_trim(
                    src_video=clean_target,
                    out_video=args.clean_out,
                    slow_factor=args.slow_factor,
                    trim_start=args.trim_start,
                    trim_end=args.trim_end,
                    crf=args.crf_clean,
                    keep_audio=args.keep_audio,
                )
            finally:
                clean_target.unlink(missing_ok=True)
        current_video = args.clean_out
    elif args.slow_factor > 1.0 + 1e-3 or args.trim_start > 0.0 or args.trim_end > 0.0:
        run_slow_and_trim(
            src_video=current_video,
            out_video=args.clean_out,
            slow_factor=args.slow_factor,
            trim_start=args.trim_start,
            trim_end=args.trim_end,
            crf=args.crf_clean,
            keep_audio=args.keep_audio,
        )
        current_video = args.clean_out

    if args.loop_crossfade > 0.0 and args.skip_upscale:
        out_cf = args.clean_out
        if current_video.resolve() == out_cf.resolve():
            tmp_cf = out_cf.with_suffix(".cf_tmp.mp4")
            run_circular_crossfade(current_video, tmp_cf, overlap_sec=args.loop_crossfade, crf=args.crf_4k)
            tmp_cf.replace(out_cf)
        else:
            run_circular_crossfade(current_video, out_cf, overlap_sec=args.loop_crossfade, crf=args.crf_4k)
        current_video = out_cf

    if not args.skip_upscale:
        upscale_target = args.upscaled_out.with_suffix(".raw_4k.mp4") if args.loop_crossfade > 0.0 else args.upscaled_out
        run_upscale_4k(
            clean_video=current_video,
            upscaled_out=upscale_target,
            realesrgan_bin=args.realesrgan,
            model_name=args.model,
            scale=args.scale,
            crf=args.crf_4k,
            keep_temp=args.keep_temp,
        )
        if args.loop_crossfade > 0.0:
            try:
                run_circular_crossfade(upscale_target, args.upscaled_out, overlap_sec=args.loop_crossfade, crf=args.crf_4k)
            finally:
                upscale_target.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
