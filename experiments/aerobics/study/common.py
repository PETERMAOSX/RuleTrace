import os
import json
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("AQA_DATA", "data"), "aqa_v2")
DUPS = {"R30", "R31", "R32"}   # byte-identical copies of other recordings

# Teacher grades are private and never part of the repository: AQA_GRADES points to a csv `recording,grade`
# (create it on the data machine with ../make_private_ids.py).
_GRADES = None


def grade(v):
    global _GRADES
    if _GRADES is None:
        import csv
        f = Path(os.environ.get("AQA_GRADES", ROOT / "grades.csv"))
        _GRADES = {r["recording"]: float(r["grade"]) for r in csv.DictReader(open(f, encoding="utf-8"))}
    return _GRADES[v]


def load_audio_align():
    j = json.loads((ROOT / "outputs/s1/audio_align.json").read_text())
    return j, {r["video"]: r for r in j["videos"]}


def fit_beat_grid(beats):
    """Fit t_k = phase + k * period to detected beats (robust, constant tempo)."""
    b = np.asarray(beats)
    period = float(np.median(np.diff(b)))
    for _ in range(3):
        k = np.round((b - b[0]) / period)
        A = np.stack([np.ones_like(k), k], 1)
        res = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
        keep = np.abs(res) < 0.06
        phase, period = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
    return float(phase), float(period)


def limb_energy(npz):
    d = np.load(npz)
    t, k, s = d["t"], d["k2d"][:, :17], d["score"][:, :17]
    hp = (k[:, 11] + k[:, 12]) / 2
    sh = (k[:, 5] + k[:, 6]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
    kn = (k - hp[:, None]) / torso
    vel = np.linalg.norm(np.diff(kn, axis=0), axis=2) / np.diff(t)[:, None]
    vel[(s[1:] < 0.3) | (s[:-1] < 0.3)] = np.nan
    e = np.nanmean(vel[:, [7, 8, 9, 10, 13, 14, 15, 16]], axis=1)
    return t[1:], e


def estimate_beat_grid(wav, sr=22050, hop=128, approx=0.44, n_lag=32):
    """Constant-tempo beat grid from an onset envelope.

    Period: autocorrelation peak at ~n_lag beats (long lag -> sub-ms precision), parabolic
    refinement, divided by n_lag. Phase: circular mean of onset strength at that period.
    Returns (phase, period) in seconds of the given audio file's own time axis.
    """
    import librosa
    y, _ = librosa.load(wav, sr=sr)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    ac = librosa.autocorrelate(env - env.mean())
    lags = np.arange(len(ac)) * hop / sr
    m = (lags > n_lag * approx * 0.9) & (lags < n_lag * approx * 1.1)
    i = int(np.argmax(ac * m))
    a, b, c = ac[i - 1], ac[i], ac[i + 1]
    period = (i + 0.5 * (a - c) / (a - 2 * b + c)) * hop / sr / n_lag
    t = np.arange(len(env)) * hop / sr
    phase = (np.angle(np.sum(env * np.exp(2j * np.pi * t / period))) / (2 * np.pi) * period) % period
    return float(phase), float(period)
