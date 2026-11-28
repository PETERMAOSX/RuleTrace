"""Find music start/end on the reference time axis via cross-video agreement."""
import json, numpy as np, librosa
SR, HOP = 22050, 256
fps = SR / HOP
j = json.load(open("outputs/s1/audio_align.json"))
env = {}
for r in j["videos"]:
    if r["video"] in ("R30", "R31", "R32"):
        continue  # exact duplicates
    y, _ = librosa.load(f"outputs/s1/wav/{r['video']}.wav", sr=SR)
    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    env[r["video"]] = (e, r["offset_sec"])
lo, hi, W = -14.0, 106.0, 2.0
for s in np.arange(lo, hi, 1.0):
    segs = []
    for v, (e, off) in env.items():
        a = int(round((s + off) * fps)); b = a + int(W * fps)
        if a >= 0 and b <= len(e):
            x = e[a:b]; segs.append((x - x.mean()) / (x.std() + 1e-8))
    if len(segs) < 3:
        print(f"{s:6.1f} n={len(segs):2d}"); continue
    M = np.stack(segs); C = (M @ M.T) / M.shape[1]
    iu = np.triu_indices(len(segs), 1)
    print(f"{s:6.1f} n={len(segs):2d} agree={C[iu].mean():.3f}")
