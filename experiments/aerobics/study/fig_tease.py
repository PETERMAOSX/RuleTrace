import json, sys
import numpy as np, cv2, librosa
from common import ROOT, load_audio_align, limb_energy
import s5b_mllm as M
V = sys.argv[1]; OUT = ROOT / "outputs/figdata"
I = json.loads((ROOT / "outputs/s2_interval.json").read_text()); j, al = load_audio_align(); T = I["beat_period"]
y, _ = librosa.load(ROOT / f"outputs/s1/wav/{V}.wav", sr=22050); e2 = librosa.onset.onset_strength(y=y, sr=22050, hop_length=128)
t, e = limb_energy(ROOT / f"outputs/s2_pose/{V}.npz")
rs, re_, dur = I["videos"][V]["routine_start"], I["videos"][V]["routine_end"], I["videos"][V]["duration"]
np.savez_compressed(OUT / "tease.npz", env2_t=np.arange(len(e2)) * 128 / 22050, env2=e2, tease_t=t, tease_e=e / np.nanpercentile(e, 90), rs=rs, re=re_, dur=dur)
bb = M.bbox_fn(V); cap = cv2.VideoCapture(M.VID.format(V))
def calm(c0, c1):
    """beat (count index c0..c1) with the least limb motion -> sharpest frame"""
    best = None
    for c in range(c0, c1):
        tb = rs + c * T; m = np.abs(t - tb) < 0.08
        if not m.any(): continue
        v = np.nanmean(e[m])
        if best is None or v < best[0]: best = (v, tb, c)
    return best[1], best[2]
mid1, c1 = calm(5 * 8, 8 * 8); mid2, c2 = calm(13 * 8, 16 * 8); end, c3 = calm(27 * 8, 28 * 8)
times = dict(prep=rs * 0.45, start=rs + 0.05, mid1=mid1, mid2=mid2, end=end, post=min(dur - 0.1, re_ + 2.5))
json.dump({k: f"{c // 8 + 1}-{c % 8 + 1}" for k, c in (("mid1", c1), ("mid2", c2), ("end", c3))}, open(OUT / "tease_counts.json", "w"))
for n, tt in times.items():
    cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000); ok, fr = cap.read()
    x0, y0, x1, y1 = bb(tt); cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) * 1.22; w = h * 0.62
    Mx = np.float32([[450 / w, 0, 225 - cx * 450 / w], [0, 726 / h, 363 - cy * 726 / h]])
    cv2.imwrite(str(OUT / f"tease_{n}.jpg"), cv2.warpAffine(fr, Mx, (450, 726), flags=cv2.INTER_CUBIC, borderValue=(235, 235, 235)), [cv2.IMWRITE_JPEG_QUALITY, 95])
json.dump(times, open(OUT / "tease_times.json", "w")); print("ok", times)
