"""Lightweight stdlib + PyAV bridge for Node.js StageScene building, AAC pre-encoding, and NVENC probing."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

_NVENC_PYAV_OK: bool | None = None


def has_nvenc_pyav() -> bool:
    """Check whether in-process PyAV h264_nvenc is usable on this machine (no numba/PIL import)."""
    global _NVENC_PYAV_OK
    if _NVENC_PYAV_OK is not None:
        return _NVENC_PYAV_OK
    try:
        import av

        ctx = av.CodecContext.create("h264_nvenc", "w")
        ctx.width = 256
        ctx.height = 144
        ctx.pix_fmt = "nv12"
        ctx.time_base = Fraction(1, 30)
        ctx.framerate = Fraction(30, 1)
        ctx.options = {"preset": "p1", "tune": "ull", "rc": "constqp", "qp": "26", "bf": "0"}
        ctx.open()
        del ctx
        _NVENC_PYAV_OK = True
    except Exception:
        _NVENC_PYAV_OK = False
    return _NVENC_PYAV_OK


_NODE_HELPER_JS = r"""
const fs = require('fs');
const readline = require('readline');

const bundlePath = process.argv[2];
const code = fs.readFileSync(bundlePath, 'utf8');
eval(code);

const { buildStageScene, buildStageAtmosphere, findBestHighlightWindow } = globalThis.MusicScopeStage;
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const req = JSON.parse(trimmed);
    const cfg = JSON.parse(fs.readFileSync(req.cfgPath, 'utf8'));
    const scene = buildStageScene(
      cfg.result, cfg.envelopes, cfg.envelopeHz, cfg.style,
      cfg.melodies, cfg.harmonyBars, cfg.lyrics, cfg.theory,
      cfg.stemStats, cfg.multiInstruments,
    );
    const pixels = cfg.artPixels ? Uint8ClampedArray.from(cfg.artPixels) : null;
    scene.atmosphere = buildStageAtmosphere(
      pixels, cfg.artWidth || 0, cfg.artHeight || 0,
      cfg.artworkSource === 'embedded', cfg.bgVinyl || 'auto', scene.style,
    );
    const highlight = cfg.autoHighlight > 0 ? findBestHighlightWindow(scene, cfg.autoHighlight) : null;
    const start = highlight ? highlight.start : cfg.start;
    const duration = highlight ? (highlight.end - start)
      : Math.max(0.5, Math.min(cfg.duration, scene.duration - start));
    const dropTime = (highlight && highlight.dropTime != null)
      ? highlight.dropTime
      : (scene.dropTimes.find((d) => d >= start && d <= start + duration) ?? (start + duration * 0.5));

    const compact = {
      duration: scene.duration,
      bpm: scene.bpm,
      meter: scene.meter,
      barSeconds: scene.barSeconds,
      key: scene.key,
      detectedStyleId: scene.detectedStyleId,
      activeStyleId: scene.style.id,
      atmosphere: scene.atmosphere,
      activeLanes: scene.activeLanes,
      harmonyLabel: scene.harmonyLabel,
      detectedInstruments: scene.detectedInstruments,
      dropTimes: scene.dropTimes,
      measures: scene.measures,
      beats: scene.beats,
      chords: scene.chords,
      lyricWords: scene.lyricWords,
      arrangementCues: scene.arrangementCues,
      grooves: scene.grooves,
      sections: scene.sections,
      score: scene.score,
      clipStart: start,
      clipDuration: duration,
      dropTime,
      showcaseDrop: highlight ? highlight.dropTime : null,
      cues: scene.arrangementCues.filter((c) => c.time + 2.4 > start && c.time < start + duration),
    };
    fs.writeFileSync(req.outPath, JSON.stringify(compact));
    process.stdout.write('OK\n');
  } catch (err) {
    process.stdout.write('ERR:' + JSON.stringify(String(err && err.stack ? err.stack : err)) + '\n');
  }
});
"""


class AudioPreencodeJob:
    """Per-song background FFmpeg AAC pre-encoder decoupled from NodeSceneSession."""

    def __init__(
        self,
        ffmpeg_exe: str,
        master_audio: Path,
        duration: float,
        master_gain: float,
        audio_bitrate: str = "192k",
    ) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="musicscope-aac-pre-"))
        self.audio_m4a: Path | None = None
        self.audio_proc: subprocess.Popen | None = None
        self.closed = False
        if master_audio.is_file() and duration > 0.5:
            fade_out_start = max(0.0, duration - 0.55)
            af_chain = f"volume={master_gain:.6f},afade=t=in:st=0:d=0.30,afade=t=out:st={fade_out_start:.3f}:d=0.55"
            audio_m4a = self.tmp_dir / "audio.m4a"
            self.audio_m4a = audio_m4a
            self.audio_proc = subprocess.Popen(
                [
                    ffmpeg_exe, "-y", "-loglevel", "error",
                    "-ss", "0.000000", "-t", f"{duration:.6f}", "-threads", "2",
                    "-i", str(master_audio), "-af", af_chain,
                    "-vn", "-c:a", "aac", "-b:a", audio_bitrate, str(audio_m4a),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.audio_proc is not None and self.audio_proc.poll() is None:
            try:
                self.audio_proc.kill()
                self.audio_proc.wait(timeout=2)
            except Exception:
                pass
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


class NodeSceneSession:
    """Pre-warmed persistent Node.js process executing exact stageScene.ts + optional AAC pre-encoder."""

    def __init__(self, bundle_js: str) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="musicscope-gpu-stage-"))
        self.bundle_path = self.tmp_dir / "bundle.js"
        self.helper_path = self.tmp_dir / "helper.cjs"
        self.bundle_path.write_text(bundle_js, encoding="utf-8")
        self.helper_path.write_text(_NODE_HELPER_JS, encoding="utf-8")
        self.proc = subprocess.Popen(
            ["node", str(self.helper_path), str(self.bundle_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._lock = threading.Lock()
        self._seq = 0
        self.audio_m4a: Path | None = None
        self.audio_proc: subprocess.Popen | None = None
        self.closed = False

    def start_aac_preencode(
        self,
        ffmpeg_exe: str,
        master_audio: Path,
        duration: float,
        master_gain: float,
        audio_bitrate: str = "192k",
    ) -> None:
        if not master_audio.is_file() or duration <= 0.5:
            return
        fade_out_start = max(0.0, duration - 0.55)
        af_chain = f"volume={master_gain:.6f},afade=t=in:st=0:d=0.30,afade=t=out:st={fade_out_start:.3f}:d=0.55"
        audio_m4a = self.tmp_dir / "audio.m4a"
        self.audio_m4a = audio_m4a
        self.audio_proc = subprocess.Popen(
            [
                ffmpeg_exe, "-y", "-loglevel", "error",
                "-ss", "0.000000", "-t", f"{duration:.6f}", "-threads", "2",
                "-i", str(master_audio), "-af", af_chain,
                "-vn", "-c:a", "aac", "-b:a", audio_bitrate, str(audio_m4a),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def build_scene(self, cfg_dict: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            seq = self._seq
            cfg_path = self.tmp_dir / f"cfg_{seq}.json"
            out_path = self.tmp_dir / f"scene_{seq}.json"
            try:
                cfg_path.write_text(json.dumps(cfg_dict, separators=(",", ":")), encoding="utf-8")
                assert self.proc.stdin is not None and self.proc.stdout is not None
                self.proc.stdin.write(json.dumps({"cfgPath": str(cfg_path), "outPath": str(out_path)}) + "\n")
                self.proc.stdin.flush()
                resp = self.proc.stdout.readline().strip()
                if resp != "OK":
                    stderr = self.proc.stderr.read() if self.proc.stderr else ""
                    raise RuntimeError(f"Node scene builder failed: {resp} {stderr}")
                return json.loads(out_path.read_text(encoding="utf-8"))
            finally:
                cfg_path.unlink(missing_ok=True)
                out_path.unlink(missing_ok=True)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
        if self.audio_proc is not None and self.audio_proc.poll() is None:
            try:
                self.audio_proc.kill()
                self.audio_proc.wait(timeout=2)
            except Exception:
                pass
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


class GpuPrewarmHandle:
    """Per-song view over a shared persistent NodeSceneSession + owned AudioPreencodeJob or ready M4A."""

    def __init__(
        self,
        node_session: NodeSceneSession,
        audio_job: AudioPreencodeJob | None = None,
        ready_audio_m4a: Path | None = None,
    ) -> None:
        self._node = node_session
        self._audio = audio_job
        self.audio_m4a: Path | None = audio_job.audio_m4a if audio_job is not None else ready_audio_m4a
        self.audio_proc: subprocess.Popen | None = audio_job.audio_proc if audio_job is not None else None

    def build_scene(self, cfg_dict: dict[str, Any]) -> dict[str, Any]:
        return self._node.build_scene(cfg_dict)

    def close(self) -> None:
        if self._audio is not None:
            self._audio.close()


def _stage3_worker_main(req_q: Any, res_q: Any, scripts_dir: str, backend_dir: str, bundle_js: str) -> None:
    """Dedicated GIL-free Stage 3 worker process (owns persistent NodeSceneSession + Numba + PyAV NVENC)."""
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    node_sess: NodeSceneSession | None = None
    try:
        import stage_gpu_renderer as _sgr
        from render_stage_video import render_stage_video as _render_stage

        # Warm Numba disk cache and NodeSceneSession once behind Song 0's CUDA pass!
        node_sess = NodeSceneSession(bundle_js)
        _sgr.warmup_numba_kernels()
        res_q.put({"kind": "ready"})

        while True:
            msg = req_q.get()
            if msg is None:
                break
            pkt_path = Path(msg["pkt_path"])
            try:
                with pkt_path.open("rb") as fh:
                    pkt = pickle.load(fh)
            finally:
                pkt_path.unlink(missing_ok=True)
            s_idx = int(pkt["song_idx"])
            job_dir = Path(pkt["job_dir"])
            output_mp4 = Path(pkt["output_mp4"])
            ready_m4a = Path(pkt["audio_m4a"]) if pkt.get("audio_m4a") else None
            handle = GpuPrewarmHandle(node_sess, ready_audio_m4a=ready_m4a)
            t_ren = time.perf_counter()
            try:
                print(f"[3/3] Rendering Stage MV -> {output_mp4}", flush=True)
                summary = _render_stage(
                    job_dir=job_dir,
                    output_mp4=output_mp4,
                    mode="rhythmgame",
                    style=pkt["style"],
                    start=pkt["clip_start"],
                    duration=pkt["clip_duration"],
                    auto_highlight=pkt["clip_highlight"],
                    width=pkt["width"],
                    height=pkt["height"],
                    fps=pkt["fps"],
                    key=pkt["key"],
                    combined=False,
                    lyrics_path=Path(pkt["lyrics_path"]) if pkt.get("lyrics_path") else None,
                    bg_image=Path(pkt["bg_image"]) if pkt.get("bg_image") else None,
                    bg_vinyl=pkt["bg_vinyl"],
                    instruments_mode=pkt["instruments_mode"],
                    quality=pkt["quality"],
                    workers=int(pkt["workers"]),
                    encoder=pkt["encoder"],
                    renderer=pkt["renderer"],
                    precomputed=pkt["precomputed"],
                    gpu_prewarm=handle,
                )
                summary["analysis_seconds"] = round(float(pkt["analysis_seconds"]), 2)
                summary["stage3_wall_seconds"] = round(time.perf_counter() - t_ren, 2)
                summary["total_wall_seconds"] = round(time.perf_counter() - float(pkt["t_song"]), 2)
                res_q.put({"kind": "done", "song_idx": s_idx, "summary": summary, "job_dir": str(job_dir)})
            except BaseException as exc:
                import traceback
                res_q.put({"kind": "error", "song_idx": s_idx, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
                break
            finally:
                handle.close()
    except BaseException as exc:
        import traceback
        res_q.put({"kind": "error", "song_idx": -1, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        if node_sess is not None:
            node_sess.close()


def start_gpu_prewarm(
    *,
    bundle_js: str,
    master_audio: Path | None = None,
    master_gain: float = 1.0,
    duration: float = 0.0,
    audio_bitrate: str = "192k",
    ffmpeg_exe: str | None = None,
    persistent_node: NodeSceneSession | None = None,
) -> NodeSceneSession | GpuPrewarmHandle | None:
    """Spawn lightweight Node.js scene engine (or reuse persistent_node) + optional AAC pre-encoder."""
    try:
        if persistent_node is not None:
            audio_job = (
                AudioPreencodeJob(ffmpeg_exe, master_audio, duration, master_gain, audio_bitrate)
                if (master_audio is not None and ffmpeg_exe and duration > 0.5)
                else None
            )
            return GpuPrewarmHandle(persistent_node, audio_job)
        sess = NodeSceneSession(bundle_js)
        if master_audio is not None and ffmpeg_exe and duration > 0.5:
            sess.start_aac_preencode(ffmpeg_exe, master_audio, duration, master_gain, audio_bitrate)
        return sess
    except Exception:
        return None
