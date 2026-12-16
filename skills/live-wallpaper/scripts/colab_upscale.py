#!/usr/bin/env python3
"""Zero-dependency streaming PyTorch 4x Real-ESRGAN upscaler for Google Colab T4 GPU."""

import argparse
import json
import math
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_URLS = {
    "realesr-animevideov3": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
    "realesrgan-x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}


class SRVGGNetCompact(nn.Module):
    """Anime/illustration Real-ESRGAN architecture (realesr-animevideov3)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Photorealistic Real-ESRGAN architecture (realesrgan-x4plus)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load_model(model_name: str, weights_dir: Path, device: torch.device, use_half: bool) -> nn.Module:
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_path = weights_dir / f"{model_name}.pth"
    if not model_path.exists():
        url = MODEL_URLS[model_name]
        print(f"[upscale] Downloading {url}...", flush=True)
        urllib.request.urlretrieve(url, model_path)

    if model_name == "realesr-animevideov3":
        model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4)
    elif model_name == "realesrgan-x4plus":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("params_ema", ckpt.get("params", ckpt))
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(device)
    if use_half:
        model.half()
    return model


def infer_image(model: nn.Module, tensor: torch.Tensor, scale: int = 4, tile: int = 0, tile_pad: int = 16) -> torch.Tensor:
    """Run full-frame or tiled 4x super-resolution inference on a (1, 3, H, W) tensor."""
    if tile <= 0:
        return model(tensor)

    _, c, h, w = tensor.shape
    output = tensor.new_zeros((1, c, h * scale, w * scale))
    tiles_x = math.ceil(w / tile)
    tiles_y = math.ceil(h / tile)

    for y in range(tiles_y):
        for x in range(tiles_x):
            in_x1 = x * tile
            in_x2 = min(in_x1 + tile, w)
            in_y1 = y * tile
            in_y2 = min(in_y1 + tile, h)

            pad_x1 = max(in_x1 - tile_pad, 0)
            pad_x2 = min(in_x2 + tile_pad, w)
            pad_y1 = max(in_y1 - tile_pad, 0)
            pad_y2 = min(in_y2 + tile_pad, h)

            in_tile = tensor[:, :, pad_y1:pad_y2, pad_x1:pad_x2]
            out_tile = model(in_tile)

            out_tile_x1 = (in_x1 - pad_x1) * scale
            out_tile_x2 = out_tile_x1 + (in_x2 - in_x1) * scale
            out_tile_y1 = (in_y1 - pad_y1) * scale
            out_tile_y2 = out_tile_y1 + (in_y2 - in_y1) * scale

            output[:, :, in_y1 * scale : in_y2 * scale, in_x1 * scale : in_x2 * scale] = out_tile[
                :, :, out_tile_y1:out_tile_y2, out_tile_x1:out_tile_x2
            ]

    return output


def main():
    parser = argparse.ArgumentParser(description="Streaming PyTorch 4x Real-ESRGAN upscaler (landscape & portrait 4K)")
    parser.add_argument("--input", default="/content/clean_720p.mp4")
    parser.add_argument("--output", default="/content/4K_wallpaper.mp4")
    parser.add_argument("--model", default="realesr-animevideov3", choices=list(MODEL_URLS.keys()))
    parser.add_argument("--work-dir", default="/content")
    parser.add_argument("--crf", type=int, default=16)
    parser.add_argument("--keep-audio", action="store_true", help="Preserve audio track (default: strip audio for silent wallpaper)")
    parser.add_argument("--tile", type=int, default=None, help="Tile size (default: 0 for animevideov3, 512 for x4plus)")
    parser.add_argument("--tile-pad", type=int, default=16, help="Tile overlap padding in pixels")
    args = parser.parse_args()

    tile = args.tile if args.tile is not None else (512 if args.model == "realesrgan-x4plus" else 0)
    work_dir = Path(args.work_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_half = device.type == "cuda"
    print(f"[upscale] Device: {device}, half={use_half}, model={args.model}, tile={tile}, tile_pad={args.tile_pad}", flush=True)

    model = load_model(args.model, work_dir / "weights", device, use_half)

    probe_raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", args.input],
        text=True,
    )
    streams = json.loads(probe_raw).get("streams", [])
    v_stream = next(s for s in streams if s.get("codec_type") == "video")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    in_w, in_h = int(v_stream["width"]), int(v_stream["height"])
    fps_str = v_stream.get("r_frame_rate", "24/1")
    is_portrait = in_h > in_w
    target_w, target_h = (2160, 3840) if is_portrait else (3840, 2160)
    raw_w, raw_h = in_w * 4, in_h * 4
    print(
        f"[upscale] Input: {in_w}x{in_h} @ {fps_str} fps -> Target 4K: {target_w}x{target_h} "
        f"(portrait={is_portrait}, keep_audio={args.keep_audio and a_stream is not None})",
        flush=True,
    )

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {args.input}")
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    encode_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{raw_w}x{raw_h}",
        "-r", fps_str,
        "-i", "-",
    ]
    if args.keep_audio and a_stream is not None:
        encode_cmd += ["-i", args.input, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
    else:
        encode_cmd += ["-map", "0:v:0", "-an"]
    if raw_w != target_w or raw_h != target_h:
        encode_cmd += ["-vf", f"scale={target_w}:{target_h}:flags=lanczos"]
    encode_cmd += [
        "-c:v", "libx264",
        "-crf", str(args.crf),
        "-preset", "slow",
        "-profile:v", "high",
        "-level:v", "5.1",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        args.output,
    ]
    print(f"[upscale] Streaming directly to FFmpeg: {' '.join(encode_cmd)}", flush=True)
    proc = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    idx = 0
    try:
        with torch.inference_mode():
            while True:
                ok, img_bgr = cap.read()
                if not ok:
                    break
                idx += 1
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
                if use_half:
                    tensor = tensor.half()
                try:
                    out_tensor = infer_image(model, tensor, scale=4, tile=tile, tile_pad=args.tile_pad)
                except torch.cuda.OutOfMemoryError:
                    if tile == 0:
                        print("[upscale] CUDA OOM on full-frame; falling back to tile=512", flush=True)
                        torch.cuda.empty_cache()
                        tile = 512
                        out_tensor = infer_image(model, tensor, scale=4, tile=tile, tile_pad=args.tile_pad)
                    else:
                        raise
                out_tensor = out_tensor.squeeze(0).float().clamp(0.0, 1.0)
                out_rgb = (out_tensor.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
                out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
                proc.stdin.write(out_bgr.tobytes())
                if idx % 12 == 0 or (total_est > 0 and idx == total_est):
                    print(f"[upscale] Processed {idx}/{total_est or '?'} frames", flush=True)
    finally:
        cap.release()
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed with exit code {ret}")

    print(f"[upscale] Encoded {idx} frames to {args.output} successfully.", flush=True)


if __name__ == "__main__":
    main()
