"""Music side of temporal grounding: onset envelopes, synchronisation to the reference track, beat grid."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SR = 22050          # audio sample rate used everywhere
HOP = 256           # envelope hop for synchronisation (~11.6 ms)


def extract_wav(video: str | Path, wav: str | Path, sr: int = SR) -> Path:
    """Mono PCM track of a video via ffmpeg (cached)."""
    wav = Path(wav)
    if not wav.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(sr), str(wav)],
                       check=True)
    return wav


def load_audio(video: str | Path, cache_dir: str | Path) -> np.ndarray:
    import librosa
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    wav = extract_wav(video, cache_dir / (Path(video).stem + ".wav"))
    y, _ = librosa.load(wav, sr=SR, mono=True)
    return y


def envelope(y: np.ndarray, sr: int = SR, hop: int = HOP) -> np.ndarray:
    """z-normalised onset-strength envelope. Only this envelope (not the music) is stored in a choreography pack."""
    import librosa
    e = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    return ((e - e.mean()) / (e.std() + 1e-8)).astype(np.float32)


def xcorr_offset(ref: np.ndarray, x: np.ndarray):
    """Lag (frames) maximising correlation, i.e. x[t+lag] ~ ref[t]; normalised correlation on the overlap; peak ratio."""
    n = len(ref) + len(x) - 1
    nfft = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(x, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)
    c = np.concatenate([c[-(len(ref) - 1):], c[:len(x)]]) if len(ref) > 1 else c[:len(x)]
    lags = np.arange(-(len(ref) - 1), len(x))
    k = int(np.argmax(c))
    lag = int(lags[k])
    a, b = (ref, x[lag:]) if lag >= 0 else (ref[-lag:], x)
    m = min(len(a), len(b))
    r = float(np.corrcoef(a[:m], b[:m])[0, 1]) if m > 2 else 0.0
    second = np.sort(c)[-50] if len(c) > 50 else 0.0
    return lag, r, float(c[k] / (abs(second) + 1e-8))


def sync_to_reference(ref_env: np.ndarray, y: np.ndarray, hop: int = HOP, sr: int = SR):
    """Seconds by which the music in `y` is delayed relative to the reference, plus correlation (same music?)."""
    lag, r, psr = xcorr_offset(ref_env, envelope(y, sr, hop))
    return lag * hop / sr, r, psr


def fit_beat_grid(beats) -> tuple[float, float]:
    """Robust constant-tempo fit t_k = phase + k * period to detected beat times."""
    b = np.asarray(beats, float)
    period = float(np.median(np.diff(b)))
    phase = float(b[0])
    for _ in range(3):
        k = np.round((b - b[0]) / period)
        A = np.stack([np.ones_like(k), k], 1)
        res = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
        keep = np.abs(res) < 0.06
        phase, period = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
    return float(phase), float(period)


def estimate_beat_grid(y: np.ndarray, sr: int = SR, hop: int = 128, approx: float = 0.44, n_lag: int = 32):
    """Constant-tempo beat grid from the onset envelope.

    Period: autocorrelation peak at ~n_lag beats (long lag -> sub-millisecond precision), parabolic refinement, / n_lag.
    Phase: circular mean of onset strength at that period. `approx` is a rough beat period (s) to search around.
    """
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    ac = librosa.autocorrelate(env - env.mean())
    lags = np.arange(len(ac)) * hop / sr
    m = (lags > n_lag * approx * 0.9) & (lags < n_lag * approx * 1.1)
    if not m.any():
        raise ValueError("audio too short for the long-lag tempo estimate; lower n_lag")
    i = int(np.argmax(ac * m))
    a, b, c = ac[i - 1], ac[i], ac[i + 1]
    period = (i + 0.5 * (a - c) / (a - 2 * b + c)) * hop / sr / n_lag
    t = np.arange(len(env)) * hop / sr
    phase = (np.angle(np.sum(env * np.exp(2j * np.pi * t / period))) / (2 * np.pi) * period) % period
    return float(phase), float(period)
