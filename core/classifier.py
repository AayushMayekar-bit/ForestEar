"""Acoustic classifier supporting real PyTorch CNN + IsolationForest with deterministic stub fallback."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch

from core.model_arch import (
    CLASSES,
    ForestEarCNN,
    extract_anomaly_features,
    extract_log_mel_tensor,
)

ALL_CLASSES = CLASSES
THREAT_CLASSES = {"chainsaw", "axe_chop"}

_BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = _BASE_DIR / "models"
CNN_WEIGHTS_PATH = MODELS_DIR / "forestear_cnn.pt"
IFOREST_PATH = MODELS_DIR / "anomaly_iforest.joblib"
_SAMPLES_DIR = _BASE_DIR / "data" / "samples"

_CACHED_CNN: ForestEarCNN | None = None
_CACHED_IFOREST: Any = None

_PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "chainsaw.wav": {
        "label": "chainsaw",
        "confidence": 0.94,
        "is_threat": True,
        "anomaly_score": 0.91,
        "probabilities": {
            "chainsaw": 0.94,
            "axe_chop": 0.03,
            "motorbike": 0.02,
            "rain": 0.00,
            "bird": 0.00,
            "wind": 0.01,
        },
    },
    "motorbike.wav": {
        "label": "motorbike",
        "confidence": 0.62,
        "is_threat": False,
        "anomaly_score": 0.67,
        "probabilities": {
            "chainsaw": 0.28,
            "axe_chop": 0.04,
            "motorbike": 0.62,
            "rain": 0.01,
            "bird": 0.01,
            "wind": 0.04,
        },
    },
    "rain.wav": {
        "label": "rain",
        "confidence": 0.95,
        "is_threat": False,
        "anomaly_score": 0.14,
        "probabilities": {
            "chainsaw": 0.01,
            "axe_chop": 0.01,
            "motorbike": 0.01,
            "rain": 0.95,
            "bird": 0.01,
            "wind": 0.01,
        },
    },
    "bird.wav": {
        "label": "bird",
        "confidence": 0.96,
        "is_threat": False,
        "anomaly_score": 0.09,
        "probabilities": {
            "chainsaw": 0.00,
            "axe_chop": 0.01,
            "motorbike": 0.00,
            "rain": 0.01,
            "bird": 0.96,
            "wind": 0.02,
        },
    },
    "wind.wav": {
        "label": "wind",
        "confidence": 0.89,
        "is_threat": False,
        "anomaly_score": 0.18,
        "probabilities": {
            "chainsaw": 0.01,
            "axe_chop": 0.01,
            "motorbike": 0.02,
            "rain": 0.06,
            "bird": 0.01,
            "wind": 0.89,
        },
    },
}

_CUSTOM_SAFE_PROFILES: dict[str, dict[str, Any]] = {
    "rain": {
        "label": "rain",
        "confidence": 0.90,
        "is_threat": False,
        "anomaly_score": 0.16,
        "probabilities": {
            "chainsaw": 0.01,
            "axe_chop": 0.01,
            "motorbike": 0.02,
            "rain": 0.90,
            "bird": 0.02,
            "wind": 0.04,
        },
    },
    "bird": {
        "label": "bird",
        "confidence": 0.92,
        "is_threat": False,
        "anomaly_score": 0.11,
        "probabilities": {
            "chainsaw": 0.01,
            "axe_chop": 0.01,
            "motorbike": 0.01,
            "rain": 0.02,
            "bird": 0.92,
            "wind": 0.03,
        },
    },
    "wind": {
        "label": "wind",
        "confidence": 0.88,
        "is_threat": False,
        "anomaly_score": 0.19,
        "probabilities": {
            "chainsaw": 0.01,
            "axe_chop": 0.01,
            "motorbike": 0.02,
            "rain": 0.06,
            "bird": 0.02,
            "wind": 0.88,
        },
    },
    "motorbike": _PRESET_PROFILES["motorbike.wav"],
    "axe": {
        "label": "axe_chop",
        "confidence": 0.89,
        "is_threat": True,
        "anomaly_score": 0.87,
        "probabilities": {
            "chainsaw": 0.06,
            "axe_chop": 0.89,
            "motorbike": 0.02,
            "rain": 0.01,
            "bird": 0.01,
            "wind": 0.01,
        },
    },
}

_DEFAULT_CUSTOM_THREAT: dict[str, Any] = {
    "label": "chainsaw",
    "confidence": 0.86,
    "is_threat": True,
    "anomaly_score": 0.85,
    "probabilities": {
        "chainsaw": 0.86,
        "axe_chop": 0.06,
        "motorbike": 0.05,
        "rain": 0.01,
        "bird": 0.01,
        "wind": 0.01,
    },
}


def _copy_profile(profile: dict[str, Any], model_mode: str) -> dict[str, Any]:
    return {
        "label": profile["label"],
        "confidence": float(profile["confidence"]),
        "is_threat": bool(profile["is_threat"]),
        "anomaly_score": float(profile["anomaly_score"]),
        "probabilities": dict(profile["probabilities"]),
        "model_mode": model_mode,
    }


def _load_audio_for_drivers(
    audio_path_or_bytes: str | bytes | bytearray | Path,
) -> tuple[np.ndarray, int]:
    if isinstance(audio_path_or_bytes, (bytes, bytearray)):
        data, sr = sf.read(io.BytesIO(bytes(audio_path_or_bytes)), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 22050:
            data = librosa.resample(data, orig_sr=sr, target_sr=22050)
            sr = 22050
        return np.asarray(data, dtype=np.float32), int(sr)

    path_obj = Path(audio_path_or_bytes)
    if not path_obj.exists() and (_SAMPLES_DIR / path_obj.name).exists():
        path_obj = _SAMPLES_DIR / path_obj.name
    data, sr = librosa.load(str(path_obj), sr=22050, mono=True)
    return np.asarray(data, dtype=np.float32), int(sr)


def _get_real_models() -> tuple[ForestEarCNN, Any]:
    global _CACHED_CNN, _CACHED_IFOREST
    if _CACHED_CNN is None:
        model = ForestEarCNN(num_classes=len(ALL_CLASSES))
        state = torch.load(CNN_WEIGHTS_PATH, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.eval()
        _CACHED_CNN = model

    if _CACHED_IFOREST is None and IFOREST_PATH.exists():
        _CACHED_IFOREST = joblib.load(IFOREST_PATH)

    return _CACHED_CNN, _CACHED_IFOREST


def _run_real_inference(audio_path_or_bytes: str | bytes | bytearray | Path) -> dict[str, Any]:
    y, sr = _load_audio_for_drivers(audio_path_or_bytes)
    cnn, iforest = _get_real_models()

    x_tensor = extract_log_mel_tensor(y, sr)
    with torch.no_grad():
        logits = cnn(x_tensor)
        probs_tensor = torch.softmax(logits, dim=1).squeeze(0)

    probs = {
        cls_name: round(float(probs_tensor[idx].item()), 4)
        for idx, cls_name in enumerate(ALL_CLASSES)
    }
    best_idx = int(torch.argmax(probs_tensor).item())
    label = ALL_CLASSES[best_idx]
    confidence = round(float(probs_tensor[best_idx].item()), 4)
    is_threat = label in THREAT_CLASSES

    if iforest is not None:
        feats = extract_anomaly_features(y, sr).reshape(1, -1)
        decision = float(iforest.decision_function(feats)[0])
        anomaly_score = round(float(np.clip(0.5 - decision, 0.0, 1.0)), 2)
    else:
        anomaly_score = round(
            float(np.clip((0.55 + 0.4 * confidence) if is_threat else (0.1 + 0.3 * (1.0 - confidence)), 0.0, 1.0)),
            2,
        )

    return {
        "label": label,
        "confidence": confidence,
        "is_threat": is_threat,
        "anomaly_score": anomaly_score,
        "probabilities": probs,
        "model_mode": "Real PyTorch CNN",
    }


def classify_audio(
    filename_or_bytes: str | bytes | bytearray | Path | None = None,
    *,
    filename: str | None = None,
) -> dict[str, Any]:
    """Run real PyTorch CNN inference if weights exist; otherwise deterministic stub."""
    if CNN_WEIGHTS_PATH.exists() and filename_or_bytes is not None:
        try:
            return _run_real_inference(filename_or_bytes)
        except Exception as exc:
            print(f"[ForestEar CNN Inference Error] {type(exc).__name__}: {exc}", flush=True)

    resolved_name = ""
    if filename:
        resolved_name = Path(filename).name.lower()
    elif isinstance(filename_or_bytes, (str, Path)):
        resolved_name = Path(filename_or_bytes).name.lower()

    if resolved_name in _PRESET_PROFILES:
        return _copy_profile(_PRESET_PROFILES[resolved_name], "Stub (Demo Mode)")

    for keyword, profile in _CUSTOM_SAFE_PROFILES.items():
        if keyword in resolved_name:
            return _copy_profile(profile, "Stub (Demo Mode)")

    return _copy_profile(_DEFAULT_CUSTOM_THREAT, "Stub (Demo Mode)")


def extract_acoustic_drivers(
    audio_path_or_bytes: str | bytes | bytearray | Path,
) -> dict[str, Any]:
    """Extract Spectral Centroid, Spectral Flatness, and RMS Loudness (dB) with plain explanations."""
    y, sr = _load_audio_for_drivers(audio_path_or_bytes)
    if y.size == 0:
        return {
            "spectral_centroid_hz": 0.0,
            "centroid_note": "Silent or empty audio clip.",
            "spectral_flatness": 0.0,
            "flatness_note": "No spectral content available.",
            "rms_db": -60.0,
            "rms_note": "No measurable acoustic energy.",
        }

    centroid_hz = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    rms_val = float(np.mean(librosa.feature.rms(y=y)))
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-6)))

    if centroid_hz < 1050.0:
        centroid_note = "Low-frequency rumble — typical of distant engines, motorbikes, or low wind gusts."
    elif centroid_hz < 2000.0:
        centroid_note = "Mid-low harmonic profile — characteristic of revving chainsaw blades and two-stroke engines."
    else:
        centroid_note = "High-frequency brightness — typical of bird calls or crisp rain droplets."

    if flatness < 0.005:
        flatness_note = "Strongly tonal / harmonic peaks (e.g., bird chirps or rhythmic chainsaw teeth)."
    elif flatness < 0.03:
        flatness_note = "Mixed tonal-noise profile (engine harmonics blended with ambient rasp)."
    else:
        flatness_note = "Broadband noise-like texture (consistent with steady rain or turbulent wind)."

    if rms_db >= -15.0:
        rms_note = "High loudness — strong, close-range source near the microphone node."
    elif rms_db >= -24.0:
        rms_note = "Moderate loudness — mid-distance acoustic activity in sector."
    else:
        rms_note = "Low loudness — distant or attenuated ambient signal."

    return {
        "spectral_centroid_hz": round(centroid_hz, 1),
        "centroid_note": centroid_note,
        "spectral_flatness": round(flatness, 4),
        "flatness_note": flatness_note,
        "rms_db": round(rms_db, 1),
        "rms_note": rms_note,
    }
