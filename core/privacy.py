"""On-device Voice Activity Detection privacy filter using Silero VAD."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

VAD_SAMPLE_RATE = 16000
_VAD_MODEL: Any = None


def _get_vad_model() -> Any:
    global _VAD_MODEL
    if _VAD_MODEL is None:
        if not hasattr(torch.jit, "load") and hasattr(
            getattr(torch.jit, "_serialization", None), "load"
        ):
            # PyTorch 2.16+ moved torch.jit.load under _serialization; silero-vad still calls torch.jit.load
            torch.jit.load = torch.jit._serialization.load  # type: ignore[attr-defined]
        _VAD_MODEL = load_silero_vad()
    return _VAD_MODEL


def _load_audio_16k(audio_path_or_bytes: str | bytes | bytearray | Path) -> np.ndarray:
    if isinstance(audio_path_or_bytes, (bytes, bytearray)):
        data, sr = sf.read(io.BytesIO(bytes(audio_path_or_bytes)), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != VAD_SAMPLE_RATE:
            data = librosa.resample(data, orig_sr=sr, target_sr=VAD_SAMPLE_RATE)
        return np.asarray(data, dtype=np.float32)

    data, _ = librosa.load(str(audio_path_or_bytes), sr=VAD_SAMPLE_RATE, mono=True)
    return np.asarray(data, dtype=np.float32)


def check_human_speech(
    audio_path_or_bytes: str | bytes | bytearray | Path,
) -> dict[str, Any]:
    """Screen audio with Silero VAD and report any detected human speech segments."""
    y_16k = _load_audio_16k(audio_path_or_bytes)
    if y_16k.size == 0:
        return {
            "speech_detected": False,
            "speech_segments": [],
            "speech_duration_sec": 0.0,
        }

    wav_tensor = torch.tensor(y_16k, dtype=torch.float32)
    model = _get_vad_model()
    segments = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=VAD_SAMPLE_RATE,
        return_seconds=True,
    )
    speech_duration = sum(
        max(0.0, float(seg["end"]) - float(seg["start"])) for seg in segments
    )
    return {
        "speech_detected": len(segments) > 0,
        "speech_segments": [
            {"start": round(float(seg["start"]), 2), "end": round(float(seg["end"]), 2)}
            for seg in segments
        ],
        "speech_duration_sec": round(speech_duration, 2),
    }
