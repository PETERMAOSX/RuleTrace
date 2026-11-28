"""S2a: whole-body 2D/3D pose extraction with simple performer tracking.

Reads frames sequentially, keeps every `stride`-th frame, runs RTMW3D (rtmlib
Wholebody3d), and selects the performer by size + temporal continuity.
Saves <out>/<video>.npz with: t, k2d (T,133,2), k3d (T,133,3), score (T,133),
valid (T,), bbox (T,4), fps_src.
"""
import os
import argparse, time
from pathlib import Path
import cv2, numpy as np
from rtmlib import Wholebody3d


def pick(k2d, sc, prev_c, img_diag):
    best, bi = -1e9, None
    for i in range(k2d.shape[0]):
        v = sc[i, :17] > 0.3
        if v.sum() < 6:
            continue
        xy = k2d[i, :17][v]
        w, h = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
        size = np.sqrt(max(w * h, 1.0)) / img_diag
        c = xy.mean(0)
        dist = 0.0 if prev_c is None else np.linalg.norm(c - prev_c) / img_diag
        s = size * sc[i, :17][v].mean() - 2.0 * dist
        if s > best:
            best, bi = s, i
    return bi


def run(video: Path, out: Path, model, stride: int):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    T, K2, K3, SC, VA, BB = [], [], [], [], [], []
    prev_c, n = None, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if n % stride == 0:
            diag = float(np.hypot(*fr.shape[:2]))
            res = model(fr)
            k3, sc, _, k2 = res[0], res[1], res[2], res[3]
            k2 = np.asarray(k2, np.float32); sc = np.asarray(sc, np.float32); k3 = np.asarray(k3, np.float32)
            if k2.ndim == 2: k2, sc, k3 = k2[None], sc[None], k3[None]
            i = pick(k2, sc, prev_c, diag) if k2.size else None
            T.append(n / fps)
            if i is None:
                K2.append(np.full((133, 2), np.nan, np.float32)); K3.append(np.full((133, 3), np.nan, np.float32))
                SC.append(np.zeros(133, np.float32)); VA.append(False); BB.append(np.full(4, np.nan, np.float32))
            else:
                K2.append(k2[i]); K3.append(k3[i]); SC.append(sc[i]); VA.append(True)
                v = sc[i, :17] > 0.3; xy = k2[i, :17][v]
                BB.append(np.array([*xy.min(0), *xy.max(0)], np.float32))
                prev_c = xy.mean(0)
        n += 1
    cap.release()
    np.savez_compressed(out / f"{video.stem}.npz", t=np.array(T, np.float32), k2d=np.stack(K2), k3d=np.stack(K3),
                        score=np.stack(SC), valid=np.array(VA), bbox=np.stack(BB), fps_src=fps, stride=stride)
    return len(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=os.path.join(os.environ.get("AQA_DATA", "data"), "GY_DATABASE/videos_30fps_720p"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_v2/outputs/s2_pose"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = Wholebody3d(mode="balanced", backend="onnxruntime", device=a.device, to_openpose=False)
    skip = {"R30", "R31", "R32"}  # byte-identical duplicates
    for v in sorted(Path(a.videos).glob("*.mp4")):
        if v.stem in skip or (a.only and v.stem not in a.only):
            continue
        if (out / f"{v.stem}.npz").exists():
            continue
        t0 = time.time(); n = run(v, out, model, a.stride)
        print(f"{v.stem}: {n} frames in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
