# Music Model Research

As of 2026-11-01, the primary sources checked for this review were model authors' GitHub repositories, Hugging Face model cards, and ONNX Runtime documentation. This review distinguishes source-code licenses from pretrained-weight licenses; a repository license does not automatically license its weights.

## Drum event detection: current MVP choice

### DrumScript does not provide a downloadable neural model

[DrumScript](https://github.com/DrumScript/DrumScript) classifies drum instruments with audio features and rules rather than machine-learning weights. It can read a drum stem; for a full mix, it can optionally use Demucs to separate four stems first. The project is Apache-2.0, requires Python >=3.9 and <3.13, is marked alpha, and says that rule-based classification and score generation still need accuracy improvements. Its output and rule pipeline may be useful references, but DrumScript is not the downloadable-weight transcription model this project needs.

### Integrable three-class mix model: frame-level drum classifier

[FrancescoZumo/frame_level_drum_classifier](https://github.com/FrancescoZumo/frame_level_drum_classifier) is a small convolutional model trained on mixtures and drum stems. The repository includes ONNX weights, and the author's web UI uses ONNX Runtime with the CPU provider. The current adapter pins these files and settings:

- Weight revision: `71271b7c304956f43545b96ec358c57e559f2f01`, the last Git revision that updated `drum_cnn.onnx`. The current main branch still contains the same weight file, but its preprocessing code has since changed.
- Weight file: [drum_cnn.onnx](https://raw.githubusercontent.com/FrancescoZumo/frame_level_drum_classifier/71271b7c304956f43545b96ec358c57e559f2f01/drum_cnn.onnx)
- File size: 1,170,784 bytes; SHA-256: `cb9957b2dab5df6b91064674a319a5d44f191f32b5e7c48e24960a107f07cae7`
- This is an older two-convolution-layer network. Input shape is `(batch, 3, 7, 80)` and output is three independent logits per frame for kick, snare, and hi-hat. Each class uses its own sigmoid, so multiple classes may be active in the same frame.

The matching settings come from checkpoint metadata and the CPU demo at the weight revision: mono 22,050 Hz, `n_fft=1024`, `hop_length=256`, 80 mel bins, and three zero-padded context frames on either side, for shape `(batch, 3, 7, 80)`. The same-revision `drum_cnn_1228_first_attempt.pth` metadata records `n_mels=80,n_fft=1024`, and the demo also uses 80 mel bins and 1024 FFT. The same-revision `dataset_preparation.py` still says `n_fft=2048`, so the upstream preprocessing files were inconsistent at that point. The adapter follows the checkpoint metadata and demo, using a 1024 FFT.

The adapter applies sigmoid to the logits and uses each class's default `>0.5` threshold rising edge as an event start. Frame time is `frame * 256 / 22050` seconds. The author's service batches 4,096 frames and enables only the CPU provider. ONNX Runtime's documented Windows CPU install is `pip install onnxruntime`; this adapter does not require Torch or CUDA. A batch input is about 26.25 MiB, calculated from its shape and float32 type. The author has not published a CPU runtime benchmark.

The adapter keeps the rising-frame sigmoid value in `confidence` and sets `confidence_kind="model"`; this is not a calibrated probability. `duration` is the length of the continuous above-threshold frame activation, not the physical decay time of a drum sound. All outputs begin unverified. The upstream main-branch README reports frame-level F1 scores for a newer 96-mel architecture (kick 0.905, snare 0.847, hi-hat 0.712). Those scores do not apply to the pinned older 80-mel ONNX weights and are not event-level transcription accuracy.

### License

The upstream GitHub repository declares [AGPL-3.0](https://github.com/FrancescoZumo/frame_level_drum_classifier/blob/main/LICENSE), and the MusicScope adapter is provided under MusicScope's AGPL-3.0 license. The repository contains `drum_cnn.onnx`, but no separate model card or explicit weight-license declaration was identified. The independent licensing scope for the weights therefore remains unclear; the repository's code license does not resolve it. The pinned source and hash support reproducibility. Before redistributing the weights with a commercial product or otherwise providing them externally, clarify their license with the rights holder.

## Other drum transcription models

| Model | Runnable assets and input/output | License and integration assessment |
|---|---|---|
| [ADTOF](https://github.com/MZehren/ADTOF) / [PyTorch port](https://github.com/xavriley/ADTOF-pytorch) | The PyTorch port provides pretrained weights. It accepts audio and outputs MIDI for kick, snare, tom, hi-hat, and cymbal across five broad classes. The port reports MDBDrums++ F1 of 88.51%, about 0.23 percentage points below the original's 88.74%. It depends on Torch, librosa, and pretty_midi; it removes TensorFlow/Keras/madmom. | The original ADTOF project explicitly uses CC BY-NC-SA 4.0, including a non-commercial restriction. The PyTorch port has no separate license declaration, and its weights come from the original project. It may suit non-commercial research checks, but is not a default model for unrestricted redistribution in a product. |
| [ADT_STR](https://github.com/pier-maker92/ADT_STR) / [Hugging Face weights](https://huggingface.co/Pierfrancesco/adt-str) | Accepts 24 kHz audio in 2.56-second chunks and outputs MIDI percussion-note onset, pitch, and velocity. It maps 26 General MIDI percussion classes and provides Safetensors weights. Each variant has about 69M parameters; the model card reports 72.3M parameters and F32. | The repository declares CC BY-SA 4.0 and requires Python >=3.10,<3.13, `torch==2.8.0`, and matching torchaudio. It needs a separate environment from the current Torch 2.5.1 setup; the model and runtime dependencies are larger than the three-class ONNX model. |

## Source separation, multi-instrument transcription, beat, and lyrics models

- **Demucs `htdemucs` / `htdemucs_6s`:** The [upstream repository](https://github.com/facebookresearch/demucs) was archived on 2025-01-01. `htdemucs` outputs drums, bass, other, and vocals. `htdemucs_6s` additionally predicts guitar and piano and serves as Stage MV's default fast FP16 6-stem backend (`--separator auto` / `htdemucs_6s`); it does not split the drum kit into kick, snare, and hi-hat, and upstream notes piano leakage on some tracks. The source repository is MIT; maintainers state in the [pretrained-weight license discussion](https://github.com/facebookresearch/demucs/issues/327) that the weights are not covered by MIT and are for scientific use only.
- **BS-RoFormer-SW (`openmirlab/bs-roformer-infer`, optional):** Supported as an optional higher-isolation 6-stem separator (`--separator roformer`) in `scripts/stage_instruments.py` with chunked CUDA inference and FP16/BF16 support. Both [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) and [openmirlab/bs-roformer-infer](https://github.com/openmirlab/bs-roformer-infer) provide MIT-licensed code. However, the community-trained six-stem `BS-RoFormer-SW` checkpoint weights list an unspecified/unknown upstream weight license; MusicScope does not bundle or relicense those weights, and commercial users should verify weight provenance separately.
- **YourMT3+ (`openmirlab/mt3-infer` / `mimbres/YourMT3`):** Used as an optional multi-instrument note transcriber in Stage MV (`scripts/stage_instruments.py`) with sparse token-grouped top-2 MoE execution, `channels_last` layout, cached BF16 adapters, and direct `mido` extraction to surface Piano, Keys, Guitar, Violin/Cello/Strings, Brass, Winds, and Synth note streams. The [openmirlab/mt3-infer](https://github.com/openmirlab/mt3-infer) inference wrapper is MIT-licensed (with Apache-2.0 adapted components), and the [mimbres/YourMT3](https://huggingface.co/mimbres/YourMT3) pretrained checkpoints are distributed under Apache-2.0, which is compatible with AGPL-3.0.
- **Beat This!:** The [author's repository](https://github.com/CPJKU/beat_this) detects beats and downbeats, not individual drum instruments. Its code and released weights are MIT. `small0` is about 8.1 MB; `final0` is about 78 MB. The official `File2Beats(checkpoint_path="small0", device="cpu")` interface returns beat and downbeat times. It requires PyTorch >=2, which is satisfied by the current Torch 2.5.1 environment. It supplies beat-grid candidates, not drum events.
- **faster-whisper (`SYSTRAN/faster-whisper`):** Used optionally in Stage MV (`scripts/render_stage_video.py`) on the separated vocal stem to generate timed lyrics when no `.lrc` sidecar file is supplied, starting with `base` for English and automatically upgrading to `small` for Mandarin (`zh`) and Japanese (`ja`) with reused language detection. `faster-whisper`, its `CTranslate2` runtime, and the upstream OpenAI Whisper weights are all MIT-licensed.

## Sources

- [DrumScript README](https://github.com/DrumScript/DrumScript)
- [Frame Level Drum Classifier README](https://github.com/FrancescoZumo/frame_level_drum_classifier); [pinned-revision checkpoint export script](https://github.com/FrancescoZumo/frame_level_drum_classifier/blob/71271b7c304956f43545b96ec358c57e559f2f01/export_to_onnx.py); [same-revision feature preparation](https://github.com/FrancescoZumo/frame_level_drum_classifier/blob/71271b7c304956f43545b96ec358c57e559f2f01/utils/dataset_preparation.py); [same-revision ONNX CPU service](https://github.com/FrancescoZumo/frame_level_drum_classifier/blob/71271b7c304956f43545b96ec358c57e559f2f01/webUI/server.py)
- [ADTOF original project](https://github.com/MZehren/ADTOF); [PyTorch port README](https://github.com/xavriley/ADTOF-pytorch)
- [ADT_STR README](https://github.com/pier-maker92/ADT_STR); [Hugging Face model card](https://huggingface.co/Pierfrancesco/adt-str)
- [Demucs README](https://github.com/facebookresearch/demucs)
- [Demucs pretrained-weight license discussion](https://github.com/facebookresearch/demucs/issues/327)
- [BS-RoFormer architecture repository](https://github.com/lucidrains/BS-RoFormer); [bs-roformer-infer toolkit](https://github.com/openmirlab/bs-roformer-infer); [community checkpoint model card](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed)
- [YourMT3 repository](https://github.com/mimbres/YourMT3); [YourMT3 Hugging Face checkpoints](https://huggingface.co/mimbres/YourMT3); [mt3-infer toolkit](https://github.com/openmirlab/mt3-infer)
- [Beat This! README](https://github.com/CPJKU/beat_this)
- [faster-whisper repository](https://github.com/SYSTRAN/faster-whisper)
- [ONNX Runtime Python install guide](https://onnxruntime.ai/docs/get-started/with-python); [threading documentation](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
