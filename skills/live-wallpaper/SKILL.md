---
name: live-wallpaper
description: 将静态底图全自动制作为 4K 无缝循环动态壁纸（gflow 动效 + 去水印 + Colab T4 超分）
---

# 4K 无缝循环动态壁纸流程

自动识别目标目录中的底图（`.png`/`.jpg`/`.jpeg`/`.webp`），串行执行以下步骤并简报进度：

## 1. 生成 720p 循环动效 (`gflow-cli`)
- 先视觉观察底图中的可动元素（眼睛、翅膀、发丝、衣摆、粒子/光效）。
- 将底图同时设为 Start Frame 和 End Frame，强制输出原生 720p 视频 `flow_720p.mp4`（禁开云端超分）。
- Prompt 模板：
  `Strictly locked-off static camera, zero camera movement, zero pan, zero zoom. Seamless looping live wallpaper animation preserving the exact artwork, subtle natural motion: <填入具体局部微动描述>.`
- 自检：抽取 0s/2s/4s/6s 帧对比，若主体死板零变化，增强动作词重试（最多 1 次）。

## 2. 水印检测与清理 (`scripts/process_wallpaper.py`)
- 调用 `scripts/process_wallpaper.py`（加 `--skip-upscale`）对比底图与 `flow_720p.mp4` 四角：
  `python3 scripts/process_wallpaper.py --video <flow_720p.mp4> --ref <底图> --clean-out <clean_720p.mp4> --skip-upscale`
- 若有水印则缩放底图对齐色彩并用高斯羽化遮罩覆盖导出 `clean_720p.mp4`；无水印则直接无损复制为 `clean_720p.mp4`。

## 3. 4 倍超分至 4K（优先 Colab T4 GPU，本地兜底）
- **权限要求**：必须在 **宿主机（Host）权限** 下执行所有 `colab` 命令（禁止在沙盒中运行）。
- **检测连接**：宿主机运行 `colab sessions`（若报未认证则改用 `colab --auth=adc sessions`）。
- **方案 A（Colab 云端）**：申请带 T4 GPU 的运行时，上传 `clean_720p.mp4` 与 `scripts/colab_upscale.py` 至 `/content/`，设 `colab exec` 超时为 600s 以上并执行：
  `python3 /content/colab_upscale.py --input /content/clean_720p.mp4 --output /content/4K_wallpaper.mp4 --model <动漫用 realesr-animevideov3 | 写实用 realesrgan-x4plus>`
  完成后将 `4K_wallpaper.mp4` 拉回原底图所在目录。
- **方案 B（本地兜底）**：仅当 Colab 配额不足或连接失败时，在宿主机权限下调用 `scripts/process_wallpaper.py`（配合本地 `tools/realesrgan-ncnn-vulkan`）完成拆帧、4 倍超分与 H.264 `yuv420p`（CRF 16）编码。

## 4. 收尾校验与清理
- 用 `ffprobe` 校验 `4K_wallpaper.mp4` 为 3840×2160 且无解码错误。
- 清理 `tmp/` 下的临时帧及 `flow_720p.mp4`、`clean_720p.mp4`（**严禁删除 `tools/`、`scripts/` 与原底图**）。
- 断开并释放云端 Colab 运行时以节省 GPU 配额。
