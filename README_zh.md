<div align="center">

# MusicScope

**导入任意歌曲，在自己的电脑上极速直出专属视觉舞台 MV。**

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB.svg)](https://www.python.org/)
[![Node.js 22+](https://img.shields.io/badge/Node.js-22%2B-339933.svg)](https://nodejs.org/)
[![CI](https://github.com/SSK015/MusicScope/actions/workflows/ci.yml/badge.svg)](https://github.com/SSK015/MusicScope/actions/workflows/ci.yml)

[English](README.md) | **简体中文**

</div>

<p align="center">
  <img src="docs/assets/stage-demo.gif" alt="MusicScope 四轨全乐队舞台实机演示 — 人声歌词、吉他、贝斯、鼓点、和弦与黑胶（公版录音）" width="880" />
  <br />
  <sub>本机实机渲染公版全乐队演示：<em>Blue Aces — USAF Heritage of America Band</em>（PD-USGov 法定公版录音）+ 梵高《星夜》（公版名画）。</sub>
</p>

---

- **音频直出 MV**：导入任意歌曲即可自动生成氛围感音乐视频，无需剪辑，也无需写提示词。
- **本机极速出片（4 分钟整曲仅需 5 秒）**：在自己的电脑上转瞬即可完成整首制作，全程离线私密且无额外费用。
- **听懂音乐的画面**：自动贴合乐器、和弦、歌词与专辑封面，为每首歌呈现专属视觉舞台。

---

## 当前适配范围与开发计划

| 维度 | 当前 v1 已适配 | 开发中（后续支持） |
|---|---|---|
| **操作系统与硬件** | **Windows 10/11 (x64) + NVIDIA RTX 30 / 40 系显卡**（建议 8 GB 及以上显存） | macOS、Linux、其他系列显卡及纯 CPU 模式 |
| **自动歌词语言** | **中文普通话（`zh`）**、**日语（`ja`）**、**英语（`en`）**（外挂 `.lrc` 不限语种） | 粤语、闽南语、韩语 |

---

## 快速上手（Windows + NVIDIA RTX 30 / 40 系显卡）

**运行环境：** Windows 10/11 (x64)、NVIDIA GeForce RTX 30 / 40 系显卡、Python 3.10–3.12（推荐 3.11）、Node.js 22+（含 `npm`），以及至少 8 GB 可用内存与磁盘空间。

```powershell
git clone https://github.com/SSK015/MusicScope.git
Set-Location MusicScope

# 1. 一键安装基础环境与 Web 工作室
.\scripts\setup.ps1 -Device cuda

# 2. 安装 Stage MV 渲染、多乐器识别与本地歌词依赖
.\.venv\Scripts\pip.exe install -r requirements-stage.txt

# 3. 传入任意本地音频，一键生成舞台 MV
.\.venv\Scripts\python.exe scripts\make_mv.py path\to\song.mp3
```

> 如果 PowerShell 拦截脚本执行，可在当前终端运行：`powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Device cuda`。

---

## 常用出片命令

支持标准本地音频格式：`.mp3`、`.flac`、`.wav`、`.m4a`、`.aac`、`.ogg`、`.opus`、`.aiff`、`.aif`、`.wma`。

```bash
# 单首整曲直出 720p30（默认全轨开启）
python scripts/make_mv.py path/to/song.mp3

# 多首流水线批量出片（--no-web-cache 跳过 Web 工作室缓存写入，速度更快、省空间）
python scripts/make_mv.py song1.mp3 song2.flac song3.ogg --no-web-cache

# 自动抓取 20 秒副歌高潮，以 1080p60 + 暖金风格输出
python scripts/make_mv.py path/to/song.mp3 --highlight 20 --1080p --style golden

# Act 1 逐轨叠加建构 + 全轨高潮组合版
python scripts/make_mv.py path/to/song.mp3 --combined --1080p
```

---

## 视觉风格与歌词语言支持

<p align="center">
  <img src="docs/assets/pd-showcase.png" alt="MusicScope 双舞台模式对比 — 四轨全乐队人声歌词舞台 vs 管弦多乐器瀑布流（公版）" width="880" />
</p>

### 4 套自适应视觉舞台风格（`--style`）

| 风格 | 视觉氛围与适用曲风 |
|---|---|
| `auto` | 根据歌曲能量、速度、专辑封面色调与调式自动匹配 |
| `golden` | 暖金聚光灯氛围，适合抒情流行、原声木吉他与怀旧曲目 |
| `anthem` | 高对比度舞台灯光，适合摇滚、完整乐队编曲与燃向副歌 |
| `aurora` | 澄澈流动极光丝带，适合古典、弦乐、钢琴与氛围器乐 |
| `cyber` | 高能霓虹视觉舞台，适合电子、合成器主导与快节奏曲目 |

### 歌词语言范围与路线图

- **v1 首版支持语种**：**中文普通话（`zh`）**、**日语（`ja`）**、**英语（`en`）**——默认启用经过验证的 v1 自动歌词白名单，基于本机自适应 `faster-whisper`（英语走 `base`，中文普通话与日语自动升级至 `small` 并内置简体中文提示引导）。其他自动检测语种会优雅回退为人声旋律结晶展示（可通过环境变量 `MUSICSCOPE_LYRIC_LANGS=all` 或逗号分隔语种码覆盖）；手动提供或自动发现的 `.lrc` 歌词文件不受语种限制。
- **v1 后续路线图**：粤语、闽南语、韩语。

---

## 本地 Web 音乐分析工作室 & 托管查看器

除一键生成舞台 MV 外，MusicScope 还内置交互式本地 Web 工作室（运行 `.\scripts\start.ps1` 并访问 `http://127.0.0.1:8765`）：

- **统一 Web Audio 时钟同步播放**：原曲与分离音轨共享单一音频时钟，支持 Solo/Mute、缩放平移与节拍对齐循环。
- **无损事件审校与滑动审鼓**：事件时间戳始终保持原始秒数且不强行吸附量化，同时发声的鼓件独立保留；内置滑动审鼓卡片、小节折叠节奏网格以及 JSON / CSV 导出。
- **可选无推理托管查看器（`viewer/`）**：轻量化 FastAPI + SQLite 查看器，支持分片 MP3 流式播放与 Nginx HTTPS/BasicAuth 部署（见 [deploy/README.md](deploy/README.md)）。

---

## 开源协议与模型许可说明

MusicScope 源码采用 **AGPL-3.0-only** 协议（见 [LICENSE](LICENSE)）。本仓库**不提交**任何预训练模型权重、外部 FFmpeg 二进制文件或商业版权音频；所有第三方组件和权重各自遵循其上游许可（详表见 [THIRD_PARTY.md](THIRD_PARTY.md) 与 [docs/RESEARCH.md](docs/RESEARCH.md)）：

| 组件 | 作用 | 代码许可 | 权重 / 二进制说明 |
|---|---|---|---|
| [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs` / `htdemucs_6s`) | Web 工作室分轨 & Stage 默认高速 FP16 6 轨分离 | MIT | 预训练权重仅限科研用途（[上游说明](https://github.com/facebookresearch/demucs/issues/327)） |
| [Beat This!](https://github.com/CPJKU/beat_this) (`small0`) | 节拍与重拍跟踪 | MIT | MIT |
| [Frame-Level Drum Classifier](https://github.com/FrancescoZumo/frame_level_drum_classifier) | 三类鼓件检测 CNN（ONNX / CUDA 驻留） | AGPL-3.0 | 上游未单独声明权重许可 |
| [mt3-infer](https://github.com/openmirlab/mt3-infer) + [YourMT3+](https://huggingface.co/mimbres/YourMT3) + [mido](https://github.com/mido/mido) | 多乐器音符转录 | MIT / Apache-2.0 | Apache-2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | 本机自适应歌词对齐（中 / 日 / 英） | MIT | MIT（OpenAI Whisper 权重） |
| [PyAV (`av`)](https://github.com/PyAV-Org/PyAV) / [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | NVENC / x264 音视频编码封装 | BSD-3-Clause / BSD-2-Clause | 预编译 wheel / 外部 FFmpeg 含 LGPL/GPL 条款；仓内不打包二进制 |
| [Numba](https://github.com/numba/numba) & [Pillow](https://github.com/python-pillow/Pillow) | 原生 AVX2 Direct-NV12 舞台渲染 | BSD-2-Clause / MIT-CMU | 通过 pip 安装 |
| [bs-roformer-infer](https://github.com/openmirlab/bs-roformer-infer) *（可选）* | 可选 `--separator roformer` 6 轨分离后端 | MIT | 社区训练权重，上游未明示许可 |
| [esbuild](https://esbuild.github.io/) | 打包 Stage TypeScript 场景与渲染脚本 | MIT | 通过 `frontend/node_modules` 安装 |

---

## 隐私、边界与延伸文档

- **纯本地处理**：分析结果写入 `data/`，模型缓存写入 `models/`，两者均已被 `.gitignore` 忽略；纯出片场景可加 `--no-web-cache` 跳过 Web 缓存写入。
- **零版权音源打包**：请仅使用你合法拥有使用权的本地音频或公版（Public Domain / CC0）录音；本仓库官方演示素材全部采用公版古典录音。
- **详细英文技术文档**：[Stage MV 详细指南与 RTX 4060 实测基准](docs/STAGE_MV.md) · [API 契约](CONTRACT.md) · [模型调研与许可](docs/RESEARCH.md) · [验证计划](docs/VALIDATION.md) · [第三方声明](THIRD_PARTY.md) · [贡献指南](CONTRIBUTING.md) · [安全策略](SECURITY.md)
