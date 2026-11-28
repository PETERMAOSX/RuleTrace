"""RTMW3D whole-body (133 kp, 2D + 3D) on frame folders or videos, GPU. Same person-tracking as pose_frames.py.
Usage: CUDA_VISIBLE_DEVICES=2 python pose_wb3d.py list.txt out_dir [--shard i/n]"""
import argparse, os, time
from pathlib import Path
import numpy as np, cv2
from rtmlib import Wholebody3d

ap = argparse.ArgumentParser(); ap.add_argument("lst"); ap.add_argument("out"); ap.add_argument("--shard", default="0/1")
ap.add_argument("--key", default="parent2"); ap.add_argument("--upscale", type=float, default=1.0); ap.add_argument("--stride", type=int, default=1)
a = ap.parse_args(); si, sn = map(int, a.shard.split("/"))
model = Wholebody3d(mode="balanced", backend="onnxruntime", device="cuda", to_openpose=False)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
items = [l.strip() for l in open(a.lst) if l.strip()][si::sn]


FNUM = []


def frames(src):
    p = Path(src)
    if p.is_dir():
        for f in sorted(p.glob("*.jpg"), key=lambda x: int(''.join(c for c in x.stem if c.isdigit()) or 0)):
            FNUM.append(int(''.join(c for c in f.stem if c.isdigit()) or 0))
            yield cv2.imread(str(f))
    else:
        cap = cv2.VideoCapture(str(p))
        while True:
            ok, fr = cap.read()
            if not ok: break
            yield fr


def _unused_pick(k2, sc, prev):
    if len(k2) == 0: return None
    c = np.array([k[:17][s[:17] > .3].mean(0) if (s[:17] > .3).any() else k[:17].mean(0) for k, s in zip(k2, sc)])
    if prev is None:
        size = [np.ptp(k[:17, 0]) * np.ptp(k[:17, 1]) * s[:17].mean() for k, s in zip(k2, sc)]
        return int(np.argmax(size))
    d = np.linalg.norm(c - prev[:2], axis=1); k = int(np.argmin(d))
    return k if d[k] < prev[2] else None


def run_frame(fr, prev_box):
    """detector boxes; keep the one nearest the previous box; if none, re-use the previous box (tracking through misses)"""
    dets = model.det_model(fr)
    dets = np.asarray(dets, np.float32).reshape(-1, 4) if len(dets) else np.zeros((0, 4), np.float32)
    box, src = None, "det"
    if len(dets):
        if prev_box is None:
            box = dets[np.argmax((dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]))]
        else:
            c = (dets[:, :2] + dets[:, 2:]) / 2; pc = (prev_box[:2] + prev_box[2:]) / 2
            d = np.linalg.norm(c - pc, axis=1); k = int(np.argmin(d))
            if d[k] < 1.5 * max(prev_box[2] - prev_box[0], prev_box[3] - prev_box[1]):
                box = dets[k]
            else:                                   # camera panned: take the largest detection instead of a stale box
                box = dets[np.argmax((dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]))]; src = "jump"
    if box is None and prev_box is not None:
        cx, cy = (prev_box[:2] + prev_box[2:]) / 2; w, h = (prev_box[2:] - prev_box[:2]) * 1.3
        box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float32); src = "track"
    if box is None:
        return None
    k3, sc, _, k2 = model.pose_model(fr, bboxes=[box])
    k2 = np.asarray(k2, np.float32).reshape(-1, 133, 2)[0]; sc = np.asarray(sc, np.float32).reshape(-1, 133)[0]
    k3 = np.asarray(k3, np.float32).reshape(-1, 133, 3)[0]
    return k2, k3, sc, box, src


t0 = time.time(); nf = 0
for i, src in enumerate(items):
    p = Path(src.rstrip("/"))
    key = f"{p.parent.name}__{p.name}" if p.is_dir() else f"{p.parent.name}__{p.stem}"
    dst = out / f"{key}.npz"
    if dst.exists(): continue
    K2, K3, S, TR = [], [], [], []; prev_box = None; wh = (0, 0); FNUM.clear(); KEPT = []
    for fi, fr in enumerate(frames(src)):
        if fr is None or fi % a.stride: continue
        KEPT.append(fi)
        wh = fr.shape[1], fr.shape[0]
        if a.upscale != 1.0:
            fr = cv2.resize(fr, None, fx=a.upscale, fy=a.upscale, interpolation=cv2.INTER_CUBIC)
        r = run_frame(fr, prev_box)
        if r is None:
            K2.append(np.full((133, 2), np.nan, np.float32)); K3.append(np.full((133, 3), np.nan, np.float32)); S.append(np.zeros(133, np.float32)); TR.append(0)
        else:
            k2, k3, sc, box, how = r
            K2.append(k2 / a.upscale); K3.append(k3); S.append(sc); TR.append({"det": 1, "track": 2, "jump": 3}[how])
            ok = sc[:17] > .3
            if ok.sum() >= 4:
                xy = k2[:17][ok]; lo, hi = xy.min(0), xy.max(0); pad = 0.15 * (hi - lo).max() + 5
                prev_box = np.r_[lo - pad, hi + pad].astype(np.float32)
            elif how in ("det", "jump"):
                prev_box = box
        nf += 1
    np.savez_compressed(dst, k2d=np.stack(K2), k3d=np.stack(K3), score=np.stack(S), wh=np.array(wh), track=np.array(TR), fnum=np.array([FNUM[i] for i in KEPT]) if FNUM else np.array(KEPT))
    if i % 25 == 0:
        print(f"[{si}] {i+1}/{len(items)} {key} {len(K2)} fr  {nf/(time.time()-t0):.1f} fps", flush=True)
print(f"[{si}] done {nf} frames {time.time()-t0:.0f}s", flush=True)
