"""PyTorch 2D CNN architecture and IsolationForest feature extractor for ForestEar."""

from __future__ import annotations

import librosa
import numpy as np
import torch
import torch.nn as nn

CLASSES: tuple[str, ...] = ("chainsaw", "axe_chop", "motorbike", "rain", "bird", "wind")
SAMPLE_RATE = 22050
N_MELS = 64
HOP_LENGTH = 704
TARGET_FRAMES = 157


class ForestEarCNN(nn.Module):
    """Lightweight 2D CNN expecting (B, 1, 64, 157) Log-Mel spectrogram tensors."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def extract_log_mel_tensor(y: np.ndarray, sr: int = SAMPLE_RATE) -> torch.Tensor:
    """Convert raw audio waveform to a standardized (1, 1, 64, 157) Log-Mel tensor."""
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    y = np.asarray(y, dtype=np.float32)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH,
        fmax=8000,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    frames = mel_db.shape[1]
    if frames < TARGET_FRAMES:
        pad_width = TARGET_FRAMES - frames
        mel_db = np.pad(
            mel_db,
            ((0, 0), (0, pad_width)),
            mode="constant",
            constant_values=float(np.min(mel_db)),
        )
    elif frames > TARGET_FRAMES:
        mel_db = mel_db[:, :TARGET_FRAMES]

    std = float(np.std(mel_db))
    mel_norm = (mel_db - float(np.mean(mel_db))) / (std if std > 1e-6 else 1.0)
    tensor = torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor


def extract_anomaly_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract a fixed 1D acoustic feature vector for IsolationForest anomaly scoring."""
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    y = np.asarray(y, dtype=np.float32)

    mfccs = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=13)
    centroid = librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE)
    flatness = librosa.feature.spectral_flatness(y=y)
    rms = librosa.feature.rms(y=y)

    vec = np.concatenate(
        [
            np.mean(mfccs, axis=1),
            np.std(mfccs, axis=1),
            [float(np.mean(centroid)), float(np.std(centroid))],
            [float(np.mean(flatness)), float(np.std(flatness))],
            [float(np.mean(rms)), float(np.std(rms))],
        ]
    )
    return vec.astype(np.float32)
