"""Whole-body 2D/3D pose extraction (RTMW3D via rtmlib) with a simple performer tracker.

Output npz keys: t (s), k2d (T,133,2) pixels, k3d (T,133,3) model units, score (T,133), valid (T,), bbox (T,4), fps_src, stride.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

_MODELS: dict = {}


def default_device() -> str:
    try:
        import onnxruntime as ort
        return "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    except Exception:
        return "cpu"


def get_model(mode: str = "balanced", device: str | None = None):
    """RTMW3D whole-body model (weights are downloaded by rtmlib on first use)."""
    device = device or default_device()
    key = (mode, device)
    if key not in _MODELS:
        from rtmlib import Wholebody3d
        _MODELS[key] = Wholebody3d(mode=mode, backend="onnxruntime", device=device, to_openpose=False)
    return _MODELS[key]


def pick(k2d, sc, prev_c, img_diag):
    """Performer = large, confident and temporally continuous person."""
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


def extract(video: str | Path, out_npz: str | Path, model=None, stride: int = 2,
            progress: Callable[[float], None] = lambda f: None) -> int:
    """Run the pose model on every `stride`-th frame of `video` and save the performer's track to `out_npz`.

    `model(frame)` must return (k3d, score, _, k2d) like rtmlib's Wholebody3d; any callable with that contract works,
    which is how the tests plug in a synthetic model.
    """
    import cv2
    model = model or get_model()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    T, K2, K3, SC, VA, BB = [], [], [], [], [], []
    prev_c, n = None, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if n % stride == 0:
            diag = float(np.hypot(*fr.shape[:2]))
            k3, sc, _, k2 = model(fr)
            k2 = np.asarray(k2, np.float32); sc = np.asarray(sc, np.float32); k3 = np.asarray(k3, np.float32)
            if k2.ndim == 2:
                k2, sc, k3 = k2[None], sc[None], k3[None]
            i = pick(k2, sc, prev_c, diag) if k2.size else None
            T.append(n / fps)
            if i is None:
                K2.append(np.full((133, 2), np.nan, np.float32)); K3.append(np.full((133, 3), np.nan, np.float32))
                SC.append(np.zeros(133, np.float32)); VA.append(False); BB.append(np.full(4, np.nan, np.float32))
            else:
                K2.append(k2[i]); K3.append(k3[i]); SC.append(sc[i]); VA.append(True)
                v = sc[i, :17] > 0.3; xy = k2[i, :17][v]
                BB.append(np.array([*xy.min(0), *xy.max(0)], np.float32)); prev_c = xy.mean(0)
            if len(T) % 30 == 0:
                progress(min(n / nfr, 1.0))
        n += 1
    cap.release()
    if not T:
        raise ValueError(f"could not read any frame from {video}")
    np.savez_compressed(out_npz, t=np.array(T, np.float32), k2d=np.stack(K2), k3d=np.stack(K3), score=np.stack(SC),
                        valid=np.array(VA), bbox=np.stack(BB), fps_src=fps, stride=stride)
    return len(T)
