<div align="center">

# live-wallpaper-skill

**把静态图往文件夹里一丢，让 AI 自己跑完 4K 无缝动态壁纸。**  
不吃本地显卡，不用开 AE / Live2D，横屏桌面和竖屏手机都能直接出片。

[English](./README.md) | 简体中文

[![Release](https://img.shields.io/github/v/release/oVu-Lab/live-wallpaper-skill?style=flat-square)](https://github.com/oVu-Lab/live-wallpaper-skill/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](./LICENSE)
[![Stars](https://img.shields.io/github/stars/oVu-Lab/live-wallpaper-skill?style=flat-square)](https://github.com/oVu-Lab/live-wallpaper-skill/stargazers)

</div>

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

## 30 秒上手

把 Skill 装进你的 AI Agent（支持 Antigravity、Claude Code、Codex、Cursor 等）：

```bash
npx skills add oVu-Lab/live-wallpaper-skill
```

往目录里放一张 `.png` / `.jpg` / `.webp` 底图，直接对 Agent 说一句：

```text
用 live-wallpaper 技能，把 ./wallpaper.png 做成 4K 无缝动态壁纸。
```

剩下的全自动：识别横竖屏、生成 720p 动效、逐秒抽帧质检、清四角水印、白嫖 Colab T4 云端 4K 超分、做 1 秒环形无缝融合，最后直接把干净的 `4K_wallpaper.mp4` 交到你手里。

---

## 为什么要写这个仓库？

之前想把一张很喜欢的二次元插画做成 4K 桌面壁纸，纯手工用 AI 工具踩了一地坑：

1. **`veo-lite` 一眨眼就崩坏**，异色瞳直接串色融成一团粉糊。
2. **首尾同帧强行锁死导致结尾僵硬**，AI 为了在最后一帧回到原图，把飘了一半的花瓣硬生生删掉。
3. **酒杯里的液体要么纹丝不动，要么转得像洗衣机。**
4. **Colab 跑 4K 超分跑到第 8 分钟 WebSocket 断线**，拉回来一个缺 `moov atom` 根本打不开的坏文件。

这些踩烂了的坑，现在全都被写进了 [`SKILL.md`](./skills/live-wallpaper/SKILL.md) 和两个零废话的 Python 脚本里，让 Agent 自己绕坑、自己抽帧验收。

---

## 流水线一览

```mermaid
flowchart LR
    A["静态底图<br/>自动识别 16:9 / 9:16"] --> B["gflow-cli<br/>omni-1.2-flash 720p"]
    B --> C{"逐秒多区域视觉抽检<br/>双眸 · 液体 · 全画面"}
    C -- "崩坏 / 不动" --> B
    C -- "通过" --> D["process_wallpaper.py<br/>四角去水印 · 光流慢放 · 裁切"]
    D --> E["Colab T4 云端 GPU<br/>流式 4 倍 Real-ESRGAN"]
    E --> F["1.0s 环形余弦融合<br/>静音 4K .mp4"]
```

- **锁死机位，只动该动的地方**：强制 `omni-1.2-flash`（拉黑易崩的 `veo-lite`），把难触发的液体/微动前置，先切眼部和关键道具特写过视觉质检，不合格绝不浪费 4K 算力。
- **拒绝假扭曲**：原生 AI 液体物理对了但节奏太快？直接走单次高精度 FFmpeg 光流慢放（`aobmc + bidir + epzs`），绝不用难看的正弦波像素扭曲糊弄。
- **真·无缝循环**：裁掉首尾强行归零段，在 4K 阶段做 1.0 秒环形余弦交叉淡入淡出，花瓣和发丝过接缝不跳帧、不凭空消失。
- **Colab 断线免疫 + 提速 2–3 倍**：远程后台脱离运行 + HTTP `colab ls` 轮询 `DONE` 标志，彻底告别长连接断线；推理帧直接流式管道进 FFmpeg（零 4K PNG 落盘不爆盘），CUDA OOM 自动切分块。
- **横竖屏通吃**：桌面横屏自动出 `3840×2160`，竖屏副屏/手机壁纸自动出 `2160×3840`。

---

## 前置环境（只需配一次）

### 1. 基础本地依赖
```bash
# macOS
brew install ffmpeg
pip install opencv-python numpy
```

### 2. Google Flow CLI 与配套技能（`ffroliva/gflow-cli`）
负责生成 720p 动效。建议顺手把它的第三方 Agent Skill 也装上，Agent 调参和续期会话会顺手很多：

```bash
uv tool install gflow-cli
uvx --from gflow-cli playwright install chromium
npx skills add ffroliva/gflow-cli   # 推荐：配套第三方技能

gflow auth login
gflow auth status
```

### 3. Google Colab CLI（免费白嫖云端 T4 GPU）
```bash
uv tool install google-colab-cli
```
> **避坑提醒**：第一次用之前，务必先在浏览器打开 [colab.research.google.com](https://colab.research.google.com/) 登录并点一下同意服务条款，不然命令行建会话会直接报错。

验证宿主机授权：
```bash
colab sessions
# 如果提示未认证，改用 ADC：
colab --auth=adc sessions
```

---

<details>
<summary><b>可选：本地 GPU 兜底工具（<code>realesrgan-ncnn-vulkan</code>）</b> — 离线 / Apple Silicon / AMD / NVIDIA</summary>

没网络或者 Colab 免费 GPU 配额用完时，可以配一个本地 Vulkan 兜底：

1. 去 [xinntao/Real-ESRGAN Releases](https://github.com/xinntao/Real-ESRGAN/releases) 下载对应系统版本（例如 macOS 下 `realesrgan-ncnn-vulkan-v0.2.0-macos.zip`）。
2. 解压到 `tools/realesrgan-ncnn-vulkan/`，确保主程序位于 `tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan` 且同级有 `models/` 目录。
3. macOS 顺手给个执行权限：
   ```bash
   chmod +x tools/realesrgan-ncnn-vulkan/realesrgan-ncnn-vulkan
   ```

</details>

<details>
<summary><b>可选：进阶手动控制 Prompt 模板</b></summary>

```text
加载 live-wallpaper 技能，识别底图横竖屏方向（16:9 或 9:16），串行跑完以下流程：

1. 用 `gflow video i2v`（`--model omni-1.2-flash --resolution 720p --duration 8`，禁用 veo-lite）生成首尾帧锁机位 `flow_720p.mp4`；把液体/微动前置，锁定异色瞳眨眼不串色，让粒子避开面部。
2. 逐秒抽取眼部、关键液体/道具与全帧图视觉质检；有崩坏或不动就在 720p 重抽。若物理准确但略快，用 `--slow-factor 1.5` 或 `1.6` 单次光流慢放。
3. 运行 `scripts/process_wallpaper.py --trim-start 0.5 --trim-end 1.0 --skip-upscale` 清四角水印、静音并裁切首尾僵硬段，输出 `clean_720p.mp4`。
4. 宿主机权限下把 `clean_720p.mp4` 与 `scripts/colab_upscale.py` 传到 Colab T4，后台脱离运行（完成后 `touch /content/DONE`），用 HTTP `colab ls` 轮询完成后拉回 `4K_raw.mp4` 并释放运行时。
5. 运行 `scripts/process_wallpaper.py --video 4K_raw.mp4 --loop-crossfade 1.0 --clean-out 4K_wallpaper.mp4 --skip-clean --skip-upscale`，用 `ffprobe` 和 `ffmpeg` 全片解码校验无误后清理临时文件。
```

</details>

<details>
<summary><b>macOS 上屏说明（1 秒无损转 <code>.mov</code>）</b></summary>

无损重封装（零画质损失，瞬间完成）：
```bash
ffmpeg -i 4K_wallpaper.mp4 -c copy -movflags +faststart 4K_wallpaper.mov
```

或硬件编码 HEVC `.mov`（体积更小，桌面播放极低占用）：
```bash
ffmpeg -i 4K_wallpaper.mp4 -c:v hevc_videotoolbox -q:v 65 -tag:v hvc1 -movflags +faststart -an 4K_wallpaper.mov
```

直接拖进 **LiveWall**、**VideoPaper**、**iWall** 或 **Aerial** 即可设为动态桌面。

</details>

<details>
<summary><b>目录结构</b></summary>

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
            ├── colab_upscale.py       # 流式 PyTorch 4 倍超分（自动支持横竖屏 4K）
            └── process_wallpaper.py   # 四角去水印、单次光流慢放、裁切与环形无缝融合
```

</details>

---

如果省下了你一晚上和视频模型、FFmpeg 参数斗智斗勇的时间，顺手点个 ⭐ Star 让更多人看到。基于 [MIT License](./LICENSE) 开源。
