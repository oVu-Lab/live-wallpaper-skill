# live-wallpaper-skill

[English](./README.md) | 简体中文

将任意静态插画、二次元立绘或摄影壁纸，全自动制作为 **4K (3840×2160) 无缝循环动态壁纸** 的开源 Agent Skill。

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

整个流水线由 AI Agent 自动编排执行：
1. **首尾帧闭环动效生成**：通过 `gflow-cli` 将静态底图同时作为首帧与尾帧，生成锁定机位、无运镜抖动的 720p 无缝循环视频。
2. **智能角标水印检测与清理**：通过 `scripts/process_wallpaper.py`（OpenCV + FFmpeg）对比原图与生成视频四角，自动识别静态水印并以高斯羽化遮罩+边缘色彩匹配无痕修复；无水印时自动无损直通。
3. **4 倍超分至 4K**：优先调用 Google Colab T4 GPU 运行零依赖 PyTorch 脚本 `scripts/colab_upscale.py`（支持动漫 `realesr-animevideov3` 与写实 `realesrgan-x4plus`），本地工具可作兜底。
4. **成片校验与清理**：自动用 `ffprobe` 校验 3840×2160 分辨率与编码完整性，清理临时文件并释放云端运行时。

---

## 目录结构

```text
.
├── LICENSE
├── README.md
├── .gitignore
└── skills/
    └── live-wallpaper/
        ├── SKILL.md
        └── scripts/
            ├── colab_upscale.py
            └── process_wallpaper.py
```

---

## 一键安装

使用 `skills` CLI 将本 Skill 安装到你的 Agent 环境中：

```bash
npx skills add oVu-Lab/live-wallpaper-skill
```

安装完成后，AI Agent 会自动发现 `live-wallpaper` 技能。

---

## 前置环境与认证准备

在首次调用前，请确保本机已准备好以下依赖与授权：

### 1. 基础命令行工具与 Python 依赖

- **FFmpeg / FFprobe**：
  ```bash
  # macOS (Homebrew)
  brew install ffmpeg
  ```
- **Python 3 图像处理依赖**（供本地去水印脚本 `scripts/process_wallpaper.py` 使用）：
  ```bash
  pip install opencv-python numpy
  ```

### 2. 安装并登录 `gflow-cli`

用于调用 Google Flow 生成首尾帧闭环动效视频：

```bash
uv tool install gflow-cli
```

安装后按照 `gflow-cli` 指引完成账号登录，确保终端可直接生成 720p 视频。

### 3. Google Colab 云端 GPU 授权

云端 4K 超分需要通过 `colab` CLI 连接 Google Colab T4 GPU：

1. **首次使用必须在浏览器中打开 Colab 官网**（https://colab.research.google.com/ ），登录你的 Google 账号并接受服务条款。
2. 回到终端运行以下命令完成会话检测与认证授权：
   ```bash
   colab sessions
   ```
   如果提示未认证，可改用 ADC 方式验证：
   ```bash
   colab --auth=adc sessions
   ```

---

## 一句话调用 Skill

将需要制作动态壁纸的静态图片（支持 `.png` / `.jpg` / `.jpeg` / `.webp`）放入工作目录后，直接向你的 AI Agent 发送一句话即可触发完整流程：

```text
使用 live-wallpaper 技能，把当前目录下的 <你的壁纸文件名> 制作为 4K 无缝循环动态壁纸。
```

---

## 零配置超级 Prompt 模板

如果你希望一次性给足控制参数（如指定画风模型、动效细节与自动校验），可以直接复制以下零配置 Prompt 模板发送给 Agent：

```text
请加载 live-wallpaper 技能，自动识别目标目录中的静态底图并全自动完成 4K 无缝循环动态壁纸制作：

1. 先观察底图画面中的可动元素（如发丝、衣摆、眼眸闪烁、翅膀、水面波纹、光斑或漂浮粒子），生成 720p 首尾帧闭环动效 `flow_720p.mp4`（严格锁定机位、禁止云端超分）。
   - 视频生成 Prompt 参考：
     "Strictly locked-off static camera, zero camera movement, zero pan, zero zoom. Seamless looping live wallpaper animation preserving the exact artwork, subtle natural motion: <由你根据画面自动补充局部微动描述>."
   - 抽帧自检 0s/2s/4s/6s 画面，若动效过弱则增强动作词重试一次。
2. 运行 `scripts/process_wallpaper.py` 检测并清理四角静态水印，输出 `clean_720p.mp4`。
3. 在宿主机权限下连接 Colab T4 GPU，上传 `clean_720p.mp4` 与 `scripts/colab_upscale.py` 执行 4 倍超分（动漫/插画用 `realesr-animevideov3`，写实摄影用 `realesrgan-x4plus`），导出 `4K_wallpaper.mp4` 并拉回原目录。
4. 用 `ffprobe` 校验成片为 3840x2160 且无解码错误，清理临时帧与中间视频，并释放 Colab 运行时。
```

---

## macOS 无损转 `.mov` 上屏说明

部分 macOS 动态壁纸工具或系统屏保组件偏好 `.mov` 容器格式。你可以直接用 `ffmpeg` 将生成的 `4K_wallpaper.mp4` **无损重封装** 为 `.mov`（零画质损失，瞬间完成）：

```bash
ffmpeg -i 4K_wallpaper.mp4 -c copy -movflags +faststart 4K_wallpaper.mov
```

如果你的动态壁纸工具需要 HEVC / ProRes 等特定编码的 `.mov`，也可以使用硬件加速无损感转码：

```bash
# macOS VideoToolbox 硬件编码 HEVC .mov（高画质低占用）
ffmpeg -i 4K_wallpaper.mp4 -c:v hevc_videotoolbox -q:v 65 -tag:v hvc1 -movflags +faststart -an 4K_wallpaper.mov
```

转换完成后，将 `4K_wallpaper.mov` 导入 macOS 动态壁纸应用（如 Aerial / Wallpaper Engine / iWall 等）或设为自定义动态桌面即可上屏使用。

---

## License

本项目基于 [MIT License](./LICENSE) 开源。
