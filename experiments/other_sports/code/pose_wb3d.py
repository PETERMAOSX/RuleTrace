"""RTMW3D whole-body (133 kp, 2D + 3D) on frame folders or videos, GPU. Same person-tracking as pose_frames.py.
Usage: CUDA_VISIBLE_DEVICES=2 python pose_wb3d.py list.txt out_dir [--shard i/n]"""
import argparse, os, time
from pathlib import Path
import numpy as np, cv2
from rtmlib import Wholebody3d

ap = argparse.ArgumentParser(); ap.add_argument("lst"); ap.add_argument("out"); ap.add_argument("--shard", default="0/1")
ap.add_argument("--key", default="parent2"); ap.add_argument("--upscale", type=float, default=1.0); ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--rotate_map", default=None, help="json {key: +90|-90}: rotate whole frames upright (CCW for +90, CW for -90) before pose; keypoints mapped back")
ap.add_argument("--rot_tta", action="store_true", help="also run the pose model on the person crop rotated by 90/180/270 deg; keep the most confident")
a = ap.parse_args(); si, sn = map(int, a.shard.split("/"))
model = Wholebody3d(mode="balanced", backend="onnxruntime", device="cuda", to_openpose=False)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
items = [l.strip() for l in open(a.lst) if l.strip()][si::sn]
import json as _json
ROTMAP = _json.load(open(a.rotate_map)) if a.rotate_map else {}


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
    k2, k3, sc = pose_rot(fr, box, 0)
    if a.rot_tta:
        best = sc[5:17].mean()
        for ang in (90, 180, 270):
            r = pose_rot(fr, box, ang)
            if r[2][5:17].mean() > best + 0.02: best = r[2][5:17].mean(); k2, k3, sc = r; src = src + f"@{ang}"
    return k2, k3, sc, box, src


def pose_rot(fr, box, ang):
    """top-down pose on the person rotated in-plane by ang degrees about the box centre; keypoints mapped back to the frame.
    RTMW is trained on mostly upright people; inverted divers / skaters are resolved better after rotating them upright."""
    if ang == 0:
        k3, sc, _, k2 = model.pose_model(fr, bboxes=[box])
        return np.asarray(k2, np.float32).reshape(-1, 133, 2)[0], np.asarray(k3, np.float32).reshape(-1, 133, 3)[0], np.asarray(sc, np.float32).reshape(-1, 133)[0]
    c = (box[:2] + box[2:]) / 2; side = float(max(box[2] - box[0], box[3] - box[1])); L = int(side * 1.4) + 8
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0); M[:, 2] += L / 2 - c       # frame -> patch (rotated, centred)
    patch = cv2.warpAffine(fr, M, (L, L), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    h = side * 0.55; b = np.array([L / 2 - h, L / 2 - h, L / 2 + h, L / 2 + h], np.float32)
    k3, sc, _, k2 = model.pose_model(patch, bboxes=[b])
    k2 = np.asarray(k2, np.float32).reshape(-1, 133, 2)[0]; sc = np.asarray(sc, np.float32).reshape(-1, 133)[0]; k3 = np.asarray(k3, np.float32).reshape(-1, 133, 3)[0]
    Mi = cv2.invertAffineTransform(M); k2 = k2 @ Mi[:, :2].T + Mi[:, 2]
    t = np.radians(ang); R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]], np.float32)   # undo the in-plane rotation of the 3D pose (x, y as image axes)
    k3 = k3.copy(); k3[:, :2] = k3[:, :2] @ R
    return k2, k3, sc


t0 = time.time(); nf = 0
for i, src in enumerate(items):
    p = Path(src.rstrip("/"))
    key = f"{p.parent.name}__{p.name}" if p.is_dir() else f"{p.parent.name}__{p.stem}"
    dst = out / f"{key}.npz"
    if dst.exists(): continue
    K2, K3, S, TR = [], [], [], []; prev_box = None; wh = (0, 0); FNUM.clear(); KEPT = []
    rot = int(ROTMAP.get(key, 0)) if ROTMAP else 0
    for fi, fr in enumerate(frames(src)):
        if fr is None or fi % a.stride: continue
        KEPT.append(fi)
        wh = fr.shape[1], fr.shape[0]; W0, H0 = wh
        if rot == 90: fr = cv2.rotate(fr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rot == -90: fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
        if a.upscale != 1.0:
            fr = cv2.resize(fr, None, fx=a.upscale, fy=a.upscale, interpolation=cv2.INTER_CUBIC)
        r = run_frame(fr, prev_box)
        if r is None:
            K2.append(np.full((133, 2), np.nan, np.float32)); K3.append(np.full((133, 3), np.nan, np.float32)); S.append(np.zeros(133, np.float32)); TR.append(0)
        else:
            k2, k3, sc, box, how = r
            k2o = k2 / a.upscale
            if rot == 90: k2o = np.stack([W0 - 1 - k2o[:, 1], k2o[:, 0]], 1)
            elif rot == -90: k2o = np.stack([k2o[:, 1], H0 - 1 - k2o[:, 0]], 1)
            K2.append(k2o); K3.append(k3); S.append(sc); TR.append({"det": 1, "track": 2, "jump": 3}[how.split("@")[0]] + (10 * int(how.split("@")[1]) // 90 if "@" in how else 0))
            ok = sc[:17] > .3
            if ok.sum() >= 4:
                xy = k2[:17][ok]; lo, hi = xy.min(0), xy.max(0); pad = 0.15 * (hi - lo).max() + 5
                prev_box = np.r_[lo - pad, hi + pad].astype(np.float32)
            elif how.split("@")[0] in ("det", "jump"):
                prev_box = box
        nf += 1
    np.savez_compressed(dst, k2d=np.stack(K2), k3d=np.stack(K3), score=np.stack(S), wh=np.array(wh), track=np.array(TR), fnum=np.array([FNUM[i] for i in KEPT]) if FNUM else np.array(KEPT))
    if i % 25 == 0:
        print(f"[{si}] {i+1}/{len(items)} {key} {len(K2)} fr  {nf/(time.time()-t0):.1f} fps", flush=True)
print(f"[{si}] done {nf} frames {time.time()-t0:.0f}s", flush=True)
