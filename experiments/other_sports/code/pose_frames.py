"""2D whole-body-with-feet pose (Halpe-26) on frame folders or videos with rtmlib (CPU/GPU).
Usage: python pose_frames.py <list.txt of clip dirs or videos> <out_dir> [--mode balanced] [--device cpu]
Writes <out_dir>/<clip_key>.npz with k2d (T,26,2) in pixels, score (T,26), wh (W,H), n_people (T,)"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, cv2
from rtmlib import BodyWithFeet

ap = argparse.ArgumentParser(); ap.add_argument("lst"); ap.add_argument("out"); ap.add_argument("--mode", default="balanced")
ap.add_argument("--device", default="cpu"); ap.add_argument("--backend", default="onnxruntime"); ap.add_argument("--stride", type=int, default=1)
a = ap.parse_args()
model = BodyWithFeet(mode=a.mode, backend=a.backend, device=a.device, to_openpose=False)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
items = [l.strip() for l in open(a.lst) if l.strip()]


def frames(src):
    p = Path(src)
    if p.is_dir():
        for f in sorted(p.glob("*.jpg"), key=lambda x: int(''.join(c for c in x.stem if c.isdigit()) or 0)):
            yield cv2.imread(str(f))
    else:
        cap = cv2.VideoCapture(str(p))
        while True:
            ok, fr = cap.read()
            if not ok: break
            yield fr


def pick(kps, scs, prev):
    """track the performer: largest box at start, then nearest to previous centre"""
    if len(kps) == 0:
        return None
    c = np.array([np.nanmean(k[s > 0.3], 0) if (s > 0.3).any() else k.mean(0) for k, s in zip(kps, scs)])
    if prev is None:
        size = [np.ptp(k[:, 0]) * np.ptp(k[:, 1]) * s.mean() for k, s in zip(kps, scs)]
        return int(np.argmax(size))
    d = np.linalg.norm(c - prev[:2], axis=1); k = int(np.argmin(d))
    return k if d[k] < prev[2] else None


t0 = time.time(); nf = 0
for i, src in enumerate(items):
    key = src.rstrip("/").replace("/", "__").split("FINADiving_MTL_256s__")[-1]
    key = os.path.basename(os.path.dirname(src.rstrip("/"))) + "__" + os.path.basename(src.rstrip("/")) if Path(src).is_dir() else Path(src).stem
    dst = out / f"{key}.npz"
    if dst.exists():
        continue
    K, S, NP = [], [], []; prev = None; wh = None
    for j, fr in enumerate(frames(src)):
        if fr is None: continue
        wh = fr.shape[1], fr.shape[0]
        if j % a.stride:
            continue
        kps, scs = model(fr)
        kps = np.asarray(kps).reshape(-1, 26, 2) if len(kps) else np.zeros((0, 26, 2)); scs = np.asarray(scs).reshape(-1, 26) if len(scs) else np.zeros((0, 26))
        k = pick(kps, scs, prev)
        if k is None:
            K.append(np.full((26, 2), np.nan)); S.append(np.zeros(26)); NP.append(0)
        else:
            K.append(kps[k]); S.append(scs[k]); NP.append(len(kps))
            ok = scs[k] > 0.3
            if ok.any():
                ext = max(np.ptp(kps[k][ok][:, 0]), np.ptp(kps[k][ok][:, 1]), 20.0)
                prev = np.r_[kps[k][ok].mean(0), 1.5 * ext]
        nf += 1
    np.savez_compressed(dst, k2d=np.array(K, np.float32), score=np.array(S, np.float32), wh=np.array(wh), n_people=np.array(NP))
    if i % 20 == 0:
        print(f"{i+1}/{len(items)} {key} {len(K)} frames  {nf/(time.time()-t0):.1f} fps", flush=True)
print("done", nf, "frames", round(time.time() - t0), "s")
