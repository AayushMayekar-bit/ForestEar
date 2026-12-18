---
title: ForestEar
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# ForestEar

**ForestEar** is a privacy-preserving bioacoustic forest monitoring dashboard built with Python, Streamlit, PyTorch, and Plotly for **Maharashtra's Western Ghats (Sahyadri)** reserve context. It combines on-device speech privacy filtering, deep-learning threat detection, terrain-aware ranger pathfinding, and calibrated multilingual dispatch alerts gated by human verification.

## 4-Stage Pipeline

1. **Stage 1 — Silero VAD Privacy Gate (`core/privacy.py`)**
   Screens incoming 5-second audio clips at 16 kHz in RAM for human speech using Silero VAD. Clips containing speech are discarded immediately before classification or logging.
2. **Stage 2 — 2D CNN + Isolation Forest (`core/model_arch.py`, `core/classifier.py`)**
   A lightweight 2D CNN (`ForestEarCNN`) classifies `(1, 64, 157)` Log-Mel spectrogram tensors across 6 classes (`chainsaw`, `axe_chop`, `motorbike`, `rain`, `bird`, `wind`), while a `scikit-learn` `IsolationForest` scores spectral novelty. Also computes live acoustic explainability drivers (spectral centroid, spectral flatness, and RMS dB).
3. **Stage 3 — Ecological Priority Zoning & Terrain Search (`core/search.py`, `config/forest.json`)**
   Ranks multi-sensor alerts using `Confidence × Zone Weight` (`1.5x` for Protected Old-Growth zones vs. `1.0x` for Buffer Zones) and computes optimal 4-directional paths from `RFO Base (Sahyadri)` or Beat Patrol posts using **BFS**, **Uniform Cost Search (UCS)**, and **A\*** (Manhattan / Euclidean). Visualizes both an **Esri World Imagery** satellite map and a **20×20 terrain-cost grid** (`1, 3, 5, 10`).
4. **Stage 4 — Calibrated Multilingual Dispatch & Human Verification (`core/alerts.py`)**
   Classifies detections into uncertainty tiers (`Low Uncertainty`, `Moderate Uncertainty`, `Suppressed`) and drafts **English**, **Hindi**, and **Marathi** field briefings via **Gemini AI** (`gemini-3.6-flash` / `gemini-4-hydrogen`), with automatic offline template fallback when no API key is set. Every incident requires explicit human ranger action (**Verify Threat** or **Dismiss as False Alarm**).

## Real ESC-50 Validation Metrics

Evaluated from `models/eval_metrics.json` on **48 held-out ESC-50 clips** (8 per class, stratified 80/20 split of 240 mapped clips):

| Metric | Value |
| --- | --- |
| **Accuracy** | `83.3%` |
| **Precision** | `83.5%` |
| **Recall** | `83.3%` |
| **F1-Score** | `83.3%` |
| **False-Alarm Count** | `0 / 48 clips` |

| Class | Precision | Recall | Support | Top Confuser |
| --- | --- | --- | --- | --- |
| `chainsaw` | `100.0%` | `100.0%` | 8 | None (0 errors) |
| `axe_chop` | `100.0%` | `100.0%` | 8 | None (0 errors) |
| `motorbike` | `77.8%` | `87.5%` | 8 | `rain (1/8)` |
| `rain` | `85.7%` | `75.0%` | 8 | `bird (2/8)` |
| `bird` | `62.5%` | `62.5%` | 8 | `wind (2/8) · motorbike (1/8)` |
| `wind` | `75.0%` | `75.0%` | 8 | `motorbike (1/8) · bird (1/8)` |

## Project Structure

```text
app.py                      # Streamlit dashboard (Night Patrol & Daylight themes, mobile responsive)
config/forest.json          # 20x20 terrain grid, Sahyadri geo_bounds, entities, and zone weights
core/
  privacy.py                # On-device Silero VAD speech screening
  model_arch.py             # ForestEarCNN architecture & audio feature extractors
  classifier.py             # PyTorch + IsolationForest inference (with stub fallback) & acoustic drivers
  search.py                 # BFS, UCS, A* pathfinding & ecological priority ranking
  alerts.py                 # Uncertainty calibration, Gemini AI alerts & EN/HI/MR offline templates
models/
  forestear_cnn.pt          # Trained 2D CNN weights
  anomaly_iforest.joblib    # Fitted IsolationForest model
  eval_metrics.json         # Held-out ESC-50 evaluation metrics
data/samples/               # Real ESC-50 demo clips (bird, chainsaw, motorbike, rain, wind)
scripts/
  train_model.py            # Automated ESC-50 download, training & metrics export
  generate_demo_audio.py    # Synthetic fallback WAV generator
Dockerfile                  # Hugging Face Spaces Docker config (port 7860, CPU PyTorch)
requirements.txt
```

## Run Locally

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

### Optional: Live Gemini Alerts

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Without `GEMINI_API_KEY`, the **Alert Center** automatically switches to the built-in English, Hindi, and Marathi offline templates.

## Deploy on Hugging Face Spaces (Docker SDK)

1. Create a new Space on Hugging Face using the **Docker** SDK (`Blank` template).
2. Push this repository (or upload its files) to the Space. The `Dockerfile` serves Streamlit on port `7860`.
3. Optionally add `GEMINI_API_KEY` under **Settings → Variables and secrets → Repository secrets**.
