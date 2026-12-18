"""Generate 5 synthetic 5-second demo .wav clips (22050 Hz) in data/samples/."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter

SAMPLE_RATE = 22050
DURATION_SEC = 5.0
N_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)


def _normalize_to_int16(signal: np.ndarray, peak: float = 0.85) -> np.ndarray:
    max_val = float(np.max(np.abs(signal))) or 1.0
    scaled = (signal / max_val) * peak
    return np.clip(scaled * 32767.0, -32768, 32767).astype(np.int16)


def _bandpass(signal: np.ndarray, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * SAMPLE_RATE
    b, a = butter(order, [low_hz / nyq, high_hz / nyq], btype="band")
    return lfilter(b, a, signal)


def _lowpass(signal: np.ndarray, cutoff_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * SAMPLE_RATE
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    return lfilter(b, a, signal)


def make_chainsaw(rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, DURATION_SEC, N_SAMPLES, endpoint=False)
    # Revving fundamental frequency between 95 Hz and 155 Hz
    rev_envelope = 0.55 + 0.45 * (
        0.5 * (1.0 + np.sin(2 * np.pi * 0.65 * t - 0.5))
        + 0.35 * np.exp(-((t - 2.2) ** 2) / 0.18)
        + 0.35 * np.exp(-((t - 4.0) ** 2) / 0.15)
    )
    freq = 92.0 + 58.0 * rev_envelope
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE

    # Rich harmonic buzz + metallic blade rasp
    signal = np.zeros_like(t)
    for harmonic in range(1, 12):
        weight = (1.0 / (harmonic ** 0.75)) * (1.2 if harmonic in (2, 3, 5, 7) else 0.8)
        signal += weight * np.sin(harmonic * phase)

    rasp = _bandpass(rng.normal(0.0, 1.0, N_SAMPLES), 900.0, 4200.0)
    signal = signal * (0.45 + 0.55 * rev_envelope) + 0.35 * rasp * rev_envelope
    return _normalize_to_int16(signal)


def make_rain(rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, N_SAMPLES)
    steady_rain = _bandpass(noise, 700.0, 6800.0, order=3)
    # Add random droplet pops
    droplets = np.zeros(N_SAMPLES)
    drop_indices = rng.integers(0, N_SAMPLES - 200, size=220)
    for idx in drop_indices:
        decay = np.exp(-np.arange(180) / 28.0)
        droplets[idx : idx + 180] += rng.uniform(0.3, 1.0) * decay * rng.normal(0.0, 1.0, 180)
    signal = 0.75 * steady_rain + 0.45 * _bandpass(droplets, 1200.0, 7500.0)
    return _normalize_to_int16(signal, peak=0.75)


def make_bird(rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, DURATION_SEC, N_SAMPLES, endpoint=False)
    signal = 0.03 * _bandpass(rng.normal(0.0, 1.0, N_SAMPLES), 300.0, 1800.0)

    chirp_specs = [
        (0.35, 0.18, 2600.0, 3900.0),
        (0.62, 0.14, 3400.0, 2900.0),
        (1.25, 0.22, 2400.0, 4400.0),
        (1.55, 0.15, 3800.0, 4600.0),
        (2.40, 0.25, 2900.0, 4100.0),
        (2.75, 0.18, 3500.0, 2700.0),
        (3.55, 0.20, 2500.0, 4300.0),
        (3.85, 0.22, 3200.0, 4700.0),
    ]
    for start, dur, f_start, f_end in chirp_specs:
        mask = (t >= start) & (t < start + dur)
        local_t = t[mask] - start
        norm_t = local_t / dur
        inst_freq = f_start + (f_end - f_start) * norm_t + 180.0 * np.sin(2 * np.pi * 24.0 * local_t)
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / SAMPLE_RATE
        env = np.sin(np.pi * norm_t) ** 1.4
        signal[mask] += 0.9 * env * (np.sin(phase) + 0.25 * np.sin(2.0 * phase))
    return _normalize_to_int16(signal, peak=0.80)


def make_motorbike(rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, DURATION_SEC, N_SAMPLES, endpoint=False)
    # Approach -> pass-by -> recede envelope
    pass_env = np.exp(-((t - 2.4) ** 2) / 1.5)
    freq = 68.0 + 95.0 * np.exp(-((t - 2.1) ** 2) / 1.1) - 18.0 * (t / DURATION_SEC)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE

    engine = np.zeros_like(t)
    for harmonic in range(1, 9):
        engine += (1.0 / (harmonic ** 0.9)) * np.sin(harmonic * phase)
    exhaust = _lowpass(rng.normal(0.0, 1.0, N_SAMPLES), 950.0)
    signal = (0.25 + 0.75 * pass_env) * (engine + 0.28 * exhaust)
    return _normalize_to_int16(signal)


def make_wind(rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, DURATION_SEC, N_SAMPLES, endpoint=False)
    gust = (
        0.45
        + 0.30 * np.sin(2 * np.pi * 0.28 * t + 0.4)
        + 0.25 * np.sin(2 * np.pi * 0.13 * t + 1.7)
    )
    low_noise = _lowpass(rng.normal(0.0, 1.0, N_SAMPLES), 650.0, order=3)
    mid_swish = _bandpass(rng.normal(0.0, 1.0, N_SAMPLES), 250.0, 1400.0, order=2)
    signal = gust * (0.8 * low_noise + 0.25 * mid_swish)
    return _normalize_to_int16(signal, peak=0.75)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    generators = {
        "chainsaw.wav": make_chainsaw,
        "rain.wav": make_rain,
        "bird.wav": make_bird,
        "motorbike.wav": make_motorbike,
        "wind.wav": make_wind,
    }

    for filename, fn in generators.items():
        audio = fn(rng)
        wavfile.write(out_dir / filename, SAMPLE_RATE, audio)
        print(f"Generated {out_dir / filename} ({len(audio)} samples @ {SAMPLE_RATE} Hz)")


if __name__ == "__main__":
    main()
