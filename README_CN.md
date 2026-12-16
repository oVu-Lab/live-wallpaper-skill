# live-wallpaper-skill

[English](./README.md) | 简体中文

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-live--wallpaper-purple.svg)](./skills/live-wallpaper/SKILL.md)
[![Output: 4K UHD](https://img.shields.io/badge/Output-4K%20%E6%A8%AA%E5%B1%8F%20%26%20%E7%AB%96%E5%B1%8F-ff4081.svg)](#架构流程)
[![GPU: Colab T4 + Local Vulkan](https://img.shields.io/badge/GPU-Colab%20T4%20%7C%20%E6%9C%AC%E5%9C%B0%20Vulkan-00c853.svg)](#4-可选本地-gpu-兜底工具realesrgan-ncnn-vulkan)

将任意静态插画、二次元立绘或摄影壁纸，全自动制作为 **4K（横屏 3840×2160 / 竖屏 2160×3840）无缝循环动态壁纸** 的开源 Agent Skill —— **无需本地独显**，全程由 AI Agent 自动编排、抽帧质检并交付成片。

<table>
  <tr>
    <th width="50%">静态原始底图</th>
    <th width="50%">4K 无缝循环成品（动图预览）</th>
  </tr>
  <tr>
    <td width="50%"><img src="assets/demo_static.jpg" alt="静态原始底图" width="100%" /></td>
    <td width="50%"><img src="assets/demo_live.gif" alt="4K 无缝循环成品" width="100%" /></td>
  </tr>
</table>

<sub><i>演示底图致谢：@xiriusmoon (Xirius猫ノ月) · 角色：Femme Soûle。仅作非商业技术演示，不包含在 MIT 协议授权范围内。</i></sub>

---

## 架构流程

```mermaid
flowchart LR
    A["静态底图<br/>(自动识别 16:9 / 9:16)"] --> B["1. 720p 锁机位动效<br/>gflow-cli (omni-1.2-flash)"]
    B --> C{"多区域视觉抽帧质检<br/>双眸 · 液体 · 全画面"}
    C -- "崩坏 / 静止" --> B
    C -- "通过" --> D["2. 四角去水印 + 光流慢放 + 裁切<br/>process_wallpaper.py"]
    D --> E["3. 流式 4 倍 AI 超分<br/>Colab T4 云端 GPU / 本地 Vulkan"]
    E --> F["4. 4K 1 秒环形余弦融合<br/>真无缝循环成片"]
    F --> G["4K_wallpaper.mp4<br/>3840x2160 / 2160x3840"]
```

---

## 为什么选择live-wallpaper-skill？（实战踩坑与工程加固）

普通的“图生视频 + 超分”很容易出现眼部崩坏、花瓣结尾突兀消失、Colab 断线重跑等痛点。本 Skill 将全部实战经验直接固化进了指令与脚本中：

| 常见翻车痛点 | `live-wallpaper` 的硬核解法 |
| :--- | :--- |
| **眨眼崩坏 / 异色瞳串色** | 强制使用 `omni-1.2-flash`（禁用易出 BUG 的 `veo-lite`），提示词显式锁定异色瞳色彩，并在 4K 前强制执行逐秒眼部特写抽检。 |
| **酒液/水流静止或晃动太快** | 将难触发的液体微动**前置**且去除负面抑制词；若原生 AI 物理晃动准确但偏快，使用单次高精度 FFmpeg 光流慢放（`aobmc + bidir + epzs + vsbmc`），拒绝伪像素扭曲。 |
| **首尾衔接僵硬、花瓣突兀消失** | 自动裁除 Flow 末尾强行归零段（`0.5s` / `1.0s`），并在 4K 阶段执行 **1.0 秒环形余弦交叉淡入淡出**，实现真正的丝滑无缝循环。 |
| **四角静态水印残留** | 中心裁剪对齐宽高比后扫描全部四个角落，通过 MAD 抗干扰边缘色度匹配 + 高斯羽化遮罩无痕修复；无水印则无损直通。 |
| **Colab 长连接断线与爆盘** | 采用远程守护进程脱离运行 + HTTP `colab ls` 轮询 `DONE` 标志（彻底免疫 WebSocket 断线）；流式直推 FFmpeg 编码（零 4K PNG 落盘，提速 2–3 倍）并支持 CUDA OOM 自动分块。 |
| **竖屏手机壁纸被压扁** | 全链路自动识别横竖屏方向（横屏 `3840×2160`，竖屏 `2160×3840`）。 |

---

## 一键安装

使用 `skills` CLI 将本 Skill 安装到你的 AI Agent 环境中：

```bash
npx skills add oVu-Lab/live-wallpaper-skill
```

兼容 **Antigravity**、**Claude Code**、**Codex**、**Cursor** 及所有支持开放 Agent Skills 规范的客户端。

---

## 前置环境、配套技能与可选工具

### 1. 基础命令行工具与 Python 依赖

- **FFmpeg / FFprobe**（建议 5.0+）：
  ```bash
  # macOS (Homebrew)
  brew install ffmpeg
  ```
- **Python 3 图像处理依赖**（供 `scripts/process_wallpaper.py` 使用）：
  ```bash
  pip install opencv-python numpy
  ```

### 2. 配套第三方技能与 CLI：`ffroliva/gflow-cli`（必装）

本 Skill 通过 [`ffroliva/gflow-cli`](https://github.com/ffroliva/gflow-cli) 驱动 Google Flow 生成 720p 首尾帧闭环动效。建议同时安装 CLI 工具与对应的配套 Agent Skill，让 Agent 完整掌握参数与会话恢复指令：

```bash
# 安装 gflow-cli 与 Playwright Chromium 浏览器内核
uv tool install gflow-cli
uvx --from gflow-cli playwright install chromium

# （推荐）安装配套的 gflow-cli 第三方 Agent Skill
npx skills add ffroliva/gflow-cli

# 登录你的 Google Flow 账号并验证会话
gflow auth login
gflow auth status
```

### 3. Google Colab CLI（推荐，免费白嫖云端 T4 GPU）

云端 4K 超分通过 `google-colab-cli` 调度 Google Colab T4 GPU：

```bash
uv tool install google-colab-cli
```

> **首次使用必看**：运行 CLI 命令前，请先在浏览器中打开 [Google Colab 官网](https://colab.research.google.com/) 登录账号并接受服务条款，否则 CLI 申请会话会失败。

在宿主机终端验证授权：

```bash
colab sessions
# 若提示未认证，改用 ADC 方式验证：
colab --auth=adc sessions
```

### 4. 可选本地 GPU 兜底工具：`realesrgan-ncnn-vulkan`

当你处于离线环境或 Colab 免费 GPU 配额用尽时，可配置本地 Vulkan 加速超分（支持 Apple Silicon / AMD / NVIDIA）：

1. 前往 [xinntao/Real-ESRGAN Releases](https://github.com/xinntao/Real-ESRGAN/releases) 下载对应系统的 `realesrgan-ncnn-vulkan` 压缩包（如 `realesrgan-ncnn-vulkan-v0.2.0-macos.zip`）。
2. 解压至项目目录下的 `tools/realesrgan-ncnn-vulkan/`，确保可执行文件位于 `tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan` 且同级包含 `models/` 权重目录。
3. macOS 首次使用建议赋予执行权限：
   ```bash
   chmod +x tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan
   ```

---

## 目录结构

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
            ├── colab_upscale.py       # 零依赖 PyTorch 流式 4 倍超分脚本（自动支持横竖屏 4K）
            └── process_wallpaper.py   # 四角去水印、单次光流慢放、裁切与 1 秒环形无缝融合
```

---

## 使用方法

### 一句话调用 Skill

将静态壁纸（支持 `.png` / `.jpg` / `.jpeg` / `.webp`）放入工作目录，直接对 AI Agent 说：

```text
使用 live-wallpaper 技能，把当前目录下的 <你的壁纸文件名> 制作为 4K 无缝循环动态壁纸。
```

### 零配置超级 Prompt 模板

直接复制发送给 Agent，触发全流程自动质检、防断线 Colab 超分与无缝循环交付：

```text
请加载 live-wallpaper 技能，自动识别目标目录中的静态底图与横竖屏方向（16:9 或 9:16），全自动完成 4K 无缝循环动态壁纸制作：

1. 通过 `gflow video i2v` 使用 `--model omni-1.2-flash --resolution 720p --duration 8`（禁止使用 veo-lite）生成首尾帧锁定机位的 `flow_720p.mp4`。提示词将难触发的液体/微动前置，使用正向平稳节奏词，保护异色瞳眨眼不串色，并让粒子远离面部。
2. 逐秒抽取面部特写、关键液体/道具特写与全帧图进行多区域视觉质检；若存在崩坏或静止则在 720p 阶段重抽。若原生动作物理准确但偏快，通过 `--slow-factor 1.5` 或 `1.6` 做单次高精度光流慢放。
3. 运行 `scripts/process_wallpaper.py --trim-start 0.5 --trim-end 1.0 --skip-upscale` 检测并修复四角静态水印、剥离噪声音轨并裁除首尾僵硬段，输出 `clean_720p.mp4`。
4. 在宿主机权限下连接 Colab T4 GPU，上传 `clean_720p.mp4` 与 `scripts/colab_upscale.py`，以远程后台守护进程启动超分（完成后 `touch /content/DONE`），通过 HTTP `colab ls` 轮询完成后拉回 `4K_raw.mp4` 并释放 Colab 运行时。
5. 运行 `scripts/process_wallpaper.py --video 4K_raw.mp4 --loop-crossfade 1.0 --clean-out 4K_wallpaper.mp4 --skip-clean --skip-upscale` 完成 4K 1 秒环形无缝融合，用 `ffprobe` 与 `ffmpeg` 全片解码校验无误后清理全部临时文件。
```

---

## macOS 无损转 `.mov` 上屏说明

部分 macOS 动态壁纸工具偏好 `.mov` 容器格式，可用 FFmpeg 一秒无损重封装（零画质损失）：

```bash
ffmpeg -i 4K_wallpaper.mp4 -c copy -movflags +faststart 4K_wallpaper.mov
```

如需硬件加速编码的 HEVC `.mov`（高画质低占用）：

```bash
ffmpeg -i 4K_wallpaper.mp4 -c:v hevc_videotoolbox -q:v 65 -tag:v hvc1 -movflags +faststart -an 4K_wallpaper.mov
```

将 `4K_wallpaper.mov`（或 `4K_wallpaper.mp4`）导入 **LiveWall**、**VideoPaper**、**iWall** 或 **Aerial** 即可设为动态桌面。

---

## License

本项目基于 [MIT License](./LICENSE) 开源。
