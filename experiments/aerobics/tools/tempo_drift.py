"""Check whether the beat grid drifts: local beat phase vs a fixed-period grid, per 8 s window."""
import sys, json, numpy as np, librosa
SR, HOP = 22050, 128
v = sys.argv[1]
y, _ = librosa.load(f"outputs/s1/wav/{v}.wav", sr=SR)
env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
t = librosa.frames_to_time(np.arange(len(env)), sr=SR, hop_length=HOP)
# fine global tempo via autocorrelation peak near 0.44 s, parabolic refinement
ac = librosa.autocorrelate(env - env.mean())
lags = np.arange(len(ac)) * HOP / SR
for P0 in [0.4396]:
    best = {}
    for name, rng in [("1x", (0.40, 0.48)), ("8x", (3.2, 3.84)), ("32x", (12.8, 15.4))]:
        m = (lags > rng[0]) & (lags < rng[1]); i = np.argmax(ac * m)
        a, b, c = ac[i - 1], ac[i], ac[i + 1]; di = 0.5 * (a - c) / (a - 2 * b + c)
        L = (i + di) * HOP / SR; mult = {"1x": 1, "8x": 8, "32x": 32}[name]
        best[name] = L / mult
    print("period estimates from autocorrelation:", {k: round(x, 5) for k, x in best.items()})
P = float(sys.argv[2]) if len(sys.argv) > 2 else best["32x"]
print("using period", round(P, 5), "BPM", round(60 / P, 2))
for w0 in np.arange(0, t[-1] - 8, 8):
    m = (t >= w0) & (t < w0 + 8)
    ph = np.angle(np.sum(env[m] * np.exp(2j * np.pi * t[m] / P))) / (2 * np.pi) * P
    print(f"window {w0:5.1f}s  phase {ph % P:.3f}s")
