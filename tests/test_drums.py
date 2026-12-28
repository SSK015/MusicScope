from pathlib import Path

import numpy as np
import pytest

from musicscope import drums


def test_event_decoder_keeps_simultaneous_classes_and_raw_scores() -> None:
    probabilities = np.array(
        [
            [0.62, 0.80, 0.10],
            [0.51, 0.60, 0.70],
            [0.49, 0.40, 0.75],
            [0.30, 0.20, 0.20],
        ],
        dtype=np.float32,
    )

    events = drums._events_from_probabilities(probabilities, duration_seconds=1.0)

    assert [(event["timestamp"], event["event_type"]) for event in events] == [
        (0.0, "kick"),
        (0.0, "snare"),
        (round(drums.FRAME_SECONDS, 4), "hi_hat"),
    ]
    assert events[0]["confidence"] == pytest.approx(0.62)
    assert events[0]["confidence_kind"] == "model"
    assert events[0]["source"] == "model"
    assert events[0]["verified"] is False
    assert "uncalibrated" in events[0]["method"]
    assert events[0]["duration"] == round(2 * drums.FRAME_SECONDS, 4)


def test_model_windows_match_onnx_input_layout() -> None:
    features = np.ones((3, drums.N_MELS, 2), dtype=np.float32)
    windows = drums._make_windows(features)

    assert windows.shape == (2, 3, 7, drums.N_MELS)
    assert np.count_nonzero(windows[0, :, : drums.CONTEXT, :]) == 0
    assert np.all(windows[0, :, drums.CONTEXT, :] == 1.0)


def test_empty_audio_does_not_download_or_predict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def unexpected_download(_: Path) -> Path:
        raise AssertionError("empty audio must not load a model")

    monkeypatch.setattr(drums, "_ensure_model_path", unexpected_download)

    assert drums.transcribe_drums(np.zeros(0, dtype=np.float32), 22_050, tmp_path) == []


def test_silence_does_not_download_or_predict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def unexpected_download(_: Path) -> Path:
        raise AssertionError("silence must not load a model")

    monkeypatch.setattr(drums, "_ensure_model_path", unexpected_download)

    assert drums.transcribe_drums(
        np.zeros(22_050, dtype=np.float32), 22_050, tmp_path
    ) == []


def test_events_at_or_past_clip_end_are_filtered_and_bounds_are_clamped() -> None:
    probabilities = np.array(
        [[0.9, 0.1, 0.1], [0.9, 0.1, 0.1], [0.1, 0.1, 0.9]],
        dtype=np.float32,
    )
    clip_duration = 0.01995

    events = drums._events_from_probabilities(probabilities, clip_duration)

    assert len(events) == 1
    assert events[0]["event_type"] == "kick"
    assert events[0]["timestamp"] + events[0]["duration"] <= clip_duration
    assert events[0]["duration"] == 0.0199


def test_failed_model_download_raises_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_download(*args: object, **kwargs: object) -> None:
        raise OSError("offline")

    monkeypatch.setattr(drums, "urlopen", fail_download)

    with pytest.raises(RuntimeError, match="Could not obtain the pinned drum"):
        drums.transcribe_drums(np.ones(2, dtype=np.float32), 22_050, tmp_path)

    assert not list(tmp_path.glob("*.onnx"))
