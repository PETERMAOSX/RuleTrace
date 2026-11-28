"""S1: audio-based alignment.

For every video: extract mono audio, compute an onset-strength envelope, and
cross-correlate it with a reference video's envelope. Output the time offset
(seconds the music in this video is delayed relative to the reference), the
normalized correlation peak (is it the same music?), and beat-tracking tempo.
"""
import os
import argparse, json, subprocess
from pathlib import Path
import numpy as np
import librosa

SR = 22050
HOP = 256  # ~11.6 ms per envelope frame


def load_audio(video: Path, cache: Path) -> np.ndarray:
    wav = cache / (video.stem + ".wav")
    if not wav.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1",
                        "-ar", str(SR), str(wav)], check=True)
    y, _ = librosa.load(wav, sr=SR, mono=True)
    return y


def envelope(y):
    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return (e - e.mean()) / (e.std() + 1e-8)


def xcorr_offset(ref, x):
    """Return lag (frames) maximizing correlation, i.e. x[t+lag] ~ ref[t], and normalized peak."""
    n = len(ref) + len(x) - 1
    nfft = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(x, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)
    c = np.concatenate([c[-(len(ref) - 1):], c[:len(x)]])  # lags -(len(ref)-1) .. len(x)-1
    lags = np.arange(-(len(ref) - 1), len(x))
    k = int(np.argmax(c))
    lag = int(lags[k])
    # normalized correlation on the overlap
    if lag >= 0:
        a, b = ref, x[lag:]
    else:
        a, b = ref[-lag:], x
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    r = float(np.corrcoef(a, b)[0, 1])
    second = np.sort(c)[-50] if len(c) > 50 else 0  # crude sidelobe level
    return lag, r, float(c[k] / (abs(second) + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=os.path.join(os.environ.get("AQA_DATA", "data"), "GYM_DATA"))
    ap.add_argument("--ref", default="R03")
    ap.add_argument("--out", default=os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_v2/outputs/s1"))
    a = ap.parse_args()
    out = Path(a.out); cache = out / "wav"; cache.mkdir(parents=True, exist_ok=True)
    vids = sorted(Path(a.videos).glob("*.mp4"))
    ref_y = load_audio(Path(a.videos) / f"{a.ref}.mp4", cache)
    ref_e = envelope(ref_y)
    tempo, beats = librosa.beat.beat_track(onset_envelope=librosa.onset.onset_strength(y=ref_y, sr=SR, hop_length=HOP),
                                           sr=SR, hop_length=HOP)
    ref_beats = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
    rows = []
    for v in vids:
        y = load_audio(v, cache)
        e = envelope(y)
        lag, r, psr = xcorr_offset(ref_e, e)
        t, _ = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP)
        rows.append(dict(video=v.stem, duration=round(len(y) / SR, 3),
                         offset_sec=round(lag * HOP / SR, 3), corr=round(r, 3),
                         peak_ratio=round(psr, 2), tempo=round(float(np.atleast_1d(t)[0]), 2)))
        print(rows[-1], flush=True)
    res = dict(ref=a.ref, ref_tempo=float(np.atleast_1d(tempo)[0]),
               ref_beats=[round(float(b), 3) for b in ref_beats], videos=rows)
    (out / "audio_align.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
