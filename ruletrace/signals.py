"""Pose signals: depth-scale calibration of monocular 3D keypoints and view-robust bone-direction features."""
from __future__ import annotations

import numpy as np

# COCO-17 indices (the first 17 of the 133 whole-body keypoints)
LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
BONES = {
    "L_upperarm": (LS, LE), "L_forearm": (LE, LW), "R_upperarm": (RS, RE), "R_forearm": (RE, RW),
    "L_thigh": (LH, LK), "L_shank": (LK, LA), "R_thigh": (RH, RK), "R_shank": (RK, RA),
}
BONE_NAMES = list(BONES)


def calibrate_depth(k3d, score, thr=0.5):
    """z-scale a such that 3D bone lengths are most constant over time (minimum mean coefficient of variation)."""
    best = (np.inf, 1.0)
    for a in np.geomspace(5, 2000, 120):
        cvs = []
        for i, j in BONES.values():
            ok = (score[:, i] > thr) & (score[:, j] > thr)
            if ok.sum() < 50:
                continue
            d = k3d[ok, j] - k3d[ok, i]
            L = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + (a * d[:, 2]) ** 2)
            cvs.append(L.std() / L.mean())
        if not cvs:
            continue
        m = float(np.mean(cvs))
        if m < best[0]:
            best = (m, float(a))
    return best[1], best[0]


def to_metric(k3d, a):
    """Scale z and flip y so that +y points up (image y points down)."""
    x = k3d.copy()
    x[..., 2] *= a
    x[..., 1] *= -1
    return x


def body_frame(P):
    """Per-frame orthonormal body frame: X = right->left shoulder, Y = up (hip->shoulder), Z = X x Y."""
    sh = (P[:, LS] + P[:, RS]) / 2; hp = (P[:, LH] + P[:, RH]) / 2
    X = P[:, LS] - P[:, RS]; X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    Y = sh - hp; Y = Y - (Y * X).sum(1, keepdims=True) * X; Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8
    Z = np.cross(X, Y)
    return np.stack([X, Y, Z], 1)


def bone_dirs(P, score, thr=0.4):
    """Unit bone vectors in camera and body frame plus validity: (T,8,3), (T,8,3), (T,8)."""
    R = body_frame(P)
    V = np.stack([P[:, j] - P[:, i] for i, j in BONES.values()], 1)
    V /= np.linalg.norm(V, axis=2, keepdims=True) + 1e-8
    Vb = np.einsum("tij,tbj->tbi", R, V)
    M = np.stack([(score[:, i] > thr) & (score[:, j] > thr) for i, j in BONES.values()], 1)
    return V, Vb, M


def signals_from_pose(pose: dict, drop_depth: bool = False) -> dict:
    """pose: dict-like with t, k3d (T,133|17,3), score (T,133|17). Returns the signal dict used by grounding and STL."""
    k3, sc = np.asarray(pose["k3d"])[:, :17].astype(np.float64), np.asarray(pose["score"])[:, :17]
    a, cv = calibrate_depth(k3, sc)
    P = to_metric(k3, a)
    if drop_depth:
        P[..., 2] = 0.0
    V, Vb, M = bone_dirs(P, sc)
    return dict(t=np.asarray(pose["t"], np.float64), P=P, V=V, Vb=Vb, M=M, score=sc, zscale=a, bone_cv=cv)


def load_signals(npz) -> dict:
    return signals_from_pose(np.load(npz))
