# Third-Party Notices

MusicScope source is offered under **AGPL-3.0-only** ([LICENSE](LICENSE)). The drum adapter follows an upstream AGPL-3.0 processing workflow. Runtime packages, external browsers, and downloaded model weights retain their own upstream licenses; MusicScope does not vendor or relicense third-party model checkpoints or binaries.

## Core Analysis & Web Studio

| Component | Source / License | Scope and Qualification |
|---|---|---|
| Three-class drum classifier | [FrancescoZumo/frame_level_drum_classifier](https://github.com/FrancescoZumo/frame_level_drum_classifier), AGPL-3.0 | The MusicScope adapter (`backend/musicscope/drums.py` and CUDA-resident path in `scripts/stage_gpu_analysis.py`) implements the author's mel, delta, context-window, and independent sigmoid rising-edge workflow. Original author: Francesco Zumo. The upstream repository contains `drum_cnn.onnx`, but no separately scoped weight-license declaration was identified. See `backend/musicscope/drums.py` for its pinned revision and SHA-256. |
| Demucs (`htdemucs` / `htdemucs_6s`) | [facebookresearch/demucs](https://github.com/facebookresearch/demucs), MIT code | Powers 4-stem Web Studio separation and Stage MV's default fast FP16 6-stem backend (`htdemucs_6s`). The [author's weight restriction](https://github.com/facebookresearch/demucs/issues/327) states that pretrained weights are provided only for scientific purposes, outside the code's MIT grant. Do not infer unrestricted commercial rights for the weights. |
| Beat This! | [CPJKU/beat_this](https://github.com/CPJKU/beat_this), MIT | Authors: Francesco Foscarin, Jan Schlueter, and Gerhard Widmer. The upstream README explicitly covers both code and released model weights under MIT. |
| librosa | [librosa/librosa](https://github.com/librosa/librosa), ISC | Audio signal processing and CPU fallback chroma/harmony features. |
| PyTorch / torchaudio | [pytorch/pytorch](https://github.com/pytorch/pytorch), BSD-style | Inference runtime and GPU signal processing (`cuFFT`, Conv1d CQT, FP16/BF16 inference). CUDA distributions bundle additional NVIDIA components under their own terms. |
| ONNX Runtime | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime), MIT | CPU inference for the three-class drum model. |
| NumPy / SciPy / SoundFile | BSD-style licenses in installed distributions | Numerical analysis and audio I/O. SoundFile links to `libsndfile` (LGPL). |
| FFmpeg via imageio-ffmpeg | [imageio/imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg), BSD-2-Clause wrapper | Invoked as an external subprocess. The FFmpeg binary carries its own LGPL/GPL build license; preserve binary notices if redistributing it. This repository does not vendor FFmpeg. |
| FastAPI / Uvicorn / Pydantic | MIT / BSD-3-Clause / MIT | Local analysis API and lightweight hosted viewer. |
| React / TypeScript / Vite / Lucide | MIT / Apache-2.0 / MIT / ISC | Browser interface, compilation, and icons. |

## Stage MV Engine (Native GPU Renderer, Multi-Instrument AI & Fallback Toolchain)

| Component | Source / License | Scope and Qualification |
|---|---|---|
| PyAV (`av`) | [PyAV-Org/PyAV](https://github.com/PyAV-Org/PyAV), BSD-3-Clause source | Direct video/audio encoding (`h264_nvenc` / `libx264` + AAC muxing) in `scripts/stage_gpu_renderer.py` and `scripts/stage_node_bridge.py`. Pre-built PyPI binary wheels bundle FFmpeg libraries compiled with LGPL/GPL components (such as `libx264`), which carry their own GPL/LGPL obligations if redistributed; MusicScope does not vendor PyAV wheels. |
| Numba & llvmlite | [numba/numba](https://github.com/numba/numba), BSD-2-Clause | AVX2 JIT-compiled Direct-NV12 frame rendering (`scripts/stage_gpu_renderer.py`) and DSP helpers (`scripts/stage_gpu_analysis.py`). |
| Pillow (`PIL`) | [python-pillow/Pillow](https://github.com/python-pillow/Pillow), MIT-CMU | Typography, cover-art processing, and backdrop rendering for the native Stage renderer. |
| mt3-infer | [openmirlab/mt3-infer](https://github.com/openmirlab/mt3-infer), MIT (with Apache-2.0 adapted components) | Optional multi-instrument transcription inference wrapper. |
| YourMT3+ | [mimbres/YourMT3](https://github.com/mimbres/YourMT3) & [Hugging Face checkpoints](https://huggingface.co/mimbres/YourMT3), Apache-2.0 | Optional multi-instrument transcription model weights and architecture. Apache-2.0 is compatible with AGPL-3.0. |
| mido | [mido/mido](https://github.com/mido/mido), MIT | Direct MIDI event extraction from YourMT3+ outputs in `scripts/stage_instruments.py`. |
| faster-whisper & CTranslate2 | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper), MIT | Adaptive local vocal transcription (`base` for English, automatic upgrade to `small` for Mandarin and Japanese). Upstream OpenAI Whisper weights are also MIT-licensed. |
| bs-roformer-infer *(optional)* | [openmirlab/bs-roformer-infer](https://github.com/openmirlab/bs-roformer-infer), MIT | Optional alternative 6-stem inference toolkit (`--separator roformer`) wrapping [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) (MIT). |
| BS-RoFormer-SW 6-stem weights *(optional)* | Community-trained checkpoint (e.g., [enerjazzer/BS-ROFO-SW-Fixed](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed)), license unspecified / unknown | Optional user-cached external weight asset when selecting `--separator roformer`. Not committed to this repository and not covered by the inference code's MIT license. Verify provenance before commercial use. |
| pretty_midi / PyYAML / ml-collections *(optional)* | MIT / MIT / Apache-2.0 | Optional helpers used only when enabling `--separator roformer` or legacy MIDI tooling. |
| esbuild | [evanw/esbuild](https://github.com/evanw/esbuild), MIT | Bundles `frontend/src/stageScene.ts` and `stageCanvasRenderer.ts` for the Node scene bridge and browser fallback renderer. Installed via `frontend/node_modules`. |
| Chromium / Microsoft Edge / Google Chrome | External user-installed browser | Invoked out-of-process only when using `--renderer browser` (or automatic fallback when native GPU/NVENC rendering is unavailable). Not bundled or redistributed by MusicScope. |

## Assets and User Media Policy

No copyrighted song, user recording, Python virtual environment, `node_modules` tree, compiled video, or pretrained model weight file is committed to this repository. Synthetic test audio is generated programmatically by `scripts/smoke.py` and the unit test suite. If you create public demo recordings for forks or documentation, use only audio you own or recordings explicitly released under Public Domain / CC0 terms (for example, verified Public Domain recordings from Musopen or Wikimedia Commons).

Refer to each installed package's distributed `LICENSE` and `NOTICE` files for complete third-party texts.
