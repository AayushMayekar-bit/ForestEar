"""Download ESC-50, train ForestEarCNN + IsolationForest, and export metrics & real demo clips."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import core  # noqa: E402, F401
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from core.model_arch import (  # noqa: E402
    CLASSES,
    SAMPLE_RATE,
    ForestEarCNN,
    extract_anomaly_features,
    extract_log_mel_tensor,
)
from core.privacy import check_human_speech  # noqa: E402

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
ESC50_DIR = BASE_DIR / "data" / "esc50"
ESC50_ZIP = ESC50_DIR / "esc50_master.zip"
ESC50_EXTRACTED = ESC50_DIR / "ESC-50-master"

MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "data" / "samples"

CATEGORY_MAP: dict[str, str] = {
    "chainsaw": "chainsaw",
    "hand_saw": "axe_chop",
    "engine": "motorbike",
    "rain": "rain",
    "chirping_birds": "bird",
    "wind": "wind",
}
SAFE_AMBIENT_CLASSES = {"rain", "bird", "wind"}
THREAT_CLASSES = {"chainsaw", "axe_chop"}
DEMO_EXPORT_CLASSES = ("chainsaw", "motorbike", "rain", "bird", "wind")


def download_and_extract_esc50() -> Path:
    ESC50_DIR.mkdir(parents=True, exist_ok=True)
    if not ESC50_ZIP.exists():
        print(f"Downloading ESC-50 archive from {ESC50_URL} ...")
        urllib.request.urlretrieve(ESC50_URL, ESC50_ZIP)
        print(f"Saved archive to {ESC50_ZIP}")
    else:
        print(f"Archive already exists at {ESC50_ZIP}; skipping download.")

    if not (ESC50_EXTRACTED / "meta" / "esc50.csv").exists():
        print(f"Extracting archive into {ESC50_DIR} ...")
        with zipfile.ZipFile(ESC50_ZIP, "r") as zf:
            zf.extractall(ESC50_DIR)
    else:
        print(f"Extracted dataset already exists at {ESC50_EXTRACTED}.")
    return ESC50_EXTRACTED


def load_mapped_clips(esc50_root: Path) -> tuple[list[np.ndarray], list[int], list[Path]]:
    meta_df = pd.read_csv(esc50_root / "meta" / "esc50.csv")
    filtered = meta_df[meta_df["category"].isin(CATEGORY_MAP.keys())].copy()
    filtered["target_label"] = filtered["category"].map(CATEGORY_MAP)

    audio_dir = esc50_root / "audio"
    waveforms: list[np.ndarray] = []
    labels: list[int] = []
    paths: list[Path] = []

    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
    for _, row in filtered.iterrows():
        wav_path = audio_dir / str(row["filename"])
        y, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        waveforms.append(np.asarray(y, dtype=np.float32))
        labels.append(class_to_idx[str(row["target_label"])])
        paths.append(wav_path)

    print(f"Loaded {len(waveforms)} real ESC-50 clips across {len(CLASSES)} classes.")
    return waveforms, labels, paths


def augment_waveform(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shift = int(rng.integers(-int(0.6 * SAMPLE_RATE), int(0.6 * SAMPLE_RATE) + 1))
    y_aug = np.roll(y, shift)
    gain = float(rng.uniform(0.85, 1.15))
    noise_std = float(rng.uniform(0.002, 0.012)) * (float(np.std(y_aug)) or 0.1)
    noise = rng.normal(0.0, noise_std, size=y_aug.shape).astype(np.float32)
    return np.clip(y_aug * gain + noise, -1.0, 1.0).astype(np.float32)


def build_datasets(
    waveforms: list[np.ndarray],
    labels: list[int],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    rng: np.random.Generator,
) -> tuple[TensorDataset, TensorDataset]:
    train_tensors: list[torch.Tensor] = []
    train_targets: list[int] = []

    for idx in train_idx:
        y = waveforms[idx]
        lbl = labels[idx]
        train_tensors.append(extract_log_mel_tensor(y, SAMPLE_RATE).squeeze(0))
        train_targets.append(lbl)
        for _ in range(3):
            y_aug = augment_waveform(y, rng)
            train_tensors.append(extract_log_mel_tensor(y_aug, SAMPLE_RATE).squeeze(0))
            train_targets.append(lbl)

    val_tensors = [
        extract_log_mel_tensor(waveforms[idx], SAMPLE_RATE).squeeze(0) for idx in val_idx
    ]
    val_targets = [labels[idx] for idx in val_idx]

    train_ds = TensorDataset(
        torch.stack(train_tensors, dim=0),
        torch.tensor(train_targets, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.stack(val_tensors, dim=0),
        torch.tensor(val_targets, dtype=torch.long),
    )
    return train_ds, val_ds


def train_cnn(
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    epochs: int = 40,
) -> tuple[ForestEarCNN, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ForestEarCNN on device={device} ({len(train_ds)} train samples, {len(val_ds)} val clips)...")

    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=48, shuffle=False)

    model = ForestEarCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                val_loss += float(criterion(logits, by).item()) * by.size(0)
                preds = torch.argmax(logits, dim=1)
                correct += int((preds == by).sum().item())
                total += int(by.size(0))

        acc = correct / max(total, 1)
        avg_loss = val_loss / max(total, 1)
        if acc > best_val_acc or (acc == best_val_acc and avg_loss < best_val_loss):
            best_val_acc = acc
            best_val_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 10, 20, 30, epochs):
            print(f"  Epoch {epoch:02d}/{epochs} | val_loss={avg_loss:.4f} | val_acc={acc:.3f}")

    assert best_state is not None
    model_cpu = ForestEarCNN(num_classes=len(CLASSES))
    model_cpu.load_state_dict(best_state)
    model_cpu.eval()
    return model_cpu, best_val_acc


def train_isolation_forest(
    waveforms: list[np.ndarray],
    labels: list[int],
    train_idx: np.ndarray,
) -> IsolationForest:
    safe_indices = {CLASSES.index(name) for name in SAFE_AMBIENT_CLASSES}
    feats = [
        extract_anomaly_features(waveforms[idx], SAMPLE_RATE)
        for idx in train_idx
        if labels[idx] in safe_indices
    ]
    X_safe = np.stack(feats, axis=0)
    iso = IsolationForest(contamination=0.1, random_state=42)
    iso.fit(X_safe)
    print(f"Fitted IsolationForest on {len(X_safe)} safe ambient training clips.")
    return iso


def evaluate_and_export(
    model: ForestEarCNN,
    val_ds: TensorDataset,
    val_idx: np.ndarray,
    paths: list[Path],
    labels: list[int],
) -> tuple[float, float]:
    val_x, val_y = val_ds.tensors
    with torch.no_grad():
        logits = model(val_x)
        probs = torch.softmax(logits, dim=1).numpy()
    y_true = val_y.numpy()
    y_pred = np.argmax(probs, axis=1)

    accuracy = float(np.mean(y_true == y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )

    threat_indices = {CLASSES.index(c) for c in THREAT_CLASSES}
    false_alarm_count = int(
        sum(
            1
            for yt, yp in zip(y_true, y_pred)
            if yt not in threat_indices and yp in threat_indices
        )
    )

    per_class_rows: list[dict[str, object]] = []
    for i, cls_name in enumerate(CLASSES):
        row_counts = cm[i]
        confusers = [
            (CLASSES[j], int(row_counts[j]))
            for j in range(len(CLASSES))
            if j != i and row_counts[j] > 0
        ]
        confusers.sort(key=lambda item: item[1], reverse=True)
        support_i = int(np.sum(row_counts))
        top_confuser_str = (
            " · ".join(f"{name} ({cnt}/{support_i})" for name, cnt in confusers[:2])
            if confusers
            else "None (0 errors)"
        )
        cls_stats = report[cls_name]
        per_class_rows.append(
            {
                "Class": cls_name,
                "Precision": f"{cls_stats['precision'] * 100:.1f}%",
                "Recall": f"{cls_stats['recall'] * 100:.1f}%",
                "Support": support_i,
                "Top Confuser": top_confuser_str,
            }
        )

    eval_payload = {
        "precision": round(float(prec_macro) * 100, 1),
        "recall": round(float(rec_macro) * 100, 1),
        "f1_score": round(float(f1_macro) * 100, 1),
        "accuracy": round(accuracy * 100, 1),
        "false_alarm_count": false_alarm_count,
        "total_clips": int(len(y_true)),
        "false_alarm_display": f"{false_alarm_count} / {len(y_true)} clips",
        "classes": list(CLASSES),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_rows,
        "subtitle": (
            f"Evaluated on {len(y_true)} held-out ESC-50 validation clips "
            f"({len(y_true) // len(CLASSES)} per class) loaded from models/eval_metrics.json."
        ),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = MODELS_DIR / "eval_metrics.json"
    eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    # Select cleanest held-out validation clip for each of the 5 demo sample files
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for cls_name in DEMO_EXPORT_CLASSES:
        cls_idx = CLASSES.index(cls_name)
        candidates: list[tuple[bool, bool, float, Path]] = []
        for local_i, global_i in enumerate(val_idx):
            if labels[global_i] != cls_idx:
                continue
            wav_path = paths[global_i]
            correct = int(y_pred[local_i]) == cls_idx
            conf_cls = float(probs[local_i, cls_idx])
            vad_clean = not check_human_speech(wav_path)["speech_detected"]
            candidates.append((vad_clean, correct, conf_cls, wav_path))

        candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _, is_correct, best_conf, chosen_path = candidates[0]
        dest_path = SAMPLES_DIR / f"{cls_name}.wav"
        shutil.copy2(chosen_path, dest_path)
        print(
            f"Exported demo clip {dest_path.name} <- {chosen_path.name} "
            f"(pred_match={is_correct}, p={best_conf:.2f})"
        )

    return accuracy, float(f1_macro)


def main() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    esc50_root = download_and_extract_esc50()
    waveforms, labels, paths = load_mapped_clips(esc50_root)

    indices = np.arange(len(waveforms))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.20, stratify=labels, random_state=42
    )

    train_ds, val_ds = build_datasets(waveforms, labels, train_idx, val_idx, rng)
    model, best_acc = train_cnn(train_ds, val_ds, epochs=40)
    iso = train_isolation_forest(waveforms, labels, train_idx)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cnn_path = MODELS_DIR / "forestear_cnn.pt"
    iso_path = MODELS_DIR / "anomaly_iforest.joblib"
    torch.save(model.state_dict(), cnn_path)
    joblib.dump(iso, iso_path)

    val_acc, macro_f1 = evaluate_and_export(model, val_ds, val_idx, paths, labels)
    print("\n=== ForestEar Training Complete ===")
    print(f"Final Validation Accuracy: {val_acc * 100:.1f}% (best={best_acc * 100:.1f}%)")
    print(f"Macro F1-Score:            {macro_f1 * 100:.1f}%")
    print(f"Saved CNN weights:         {cnn_path}")
    print(f"Saved IsolationForest:     {iso_path}")
    print(f"Saved Eval Metrics:        {MODELS_DIR / 'eval_metrics.json'}")
    print(f"Updated Demo Clips Dir:    {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
