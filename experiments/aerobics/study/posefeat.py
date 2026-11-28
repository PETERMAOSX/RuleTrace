"""Pose signals: depth-scale calibration and view-robust bone-direction features."""
import numpy as np

# COCO17 indices
LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
BONES = {  # name: (from, to)
    "L_upperarm": (LS, LE), "L_forearm": (LE, LW), "R_upperarm": (RS, RE), "R_forearm": (RE, RW),
    "L_thigh": (LH, LK), "L_shank": (LK, LA), "R_thigh": (RH, RK), "R_shank": (RK, RA),
}
BONE_NAMES = list(BONES)


def calibrate_depth(k3d, score, thr=0.5):
    """Find z-scale a such that 3D bone lengths are most constant over time (min mean CV)."""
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
        m = float(np.mean(cvs))
        if m < best[0]:
            best = (m, float(a))
    return best[1], best[0]


def to_metric(k3d, a):
    """Scale z and flip y so that +y is up (image y points down)."""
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
    return np.stack([X, Y, Z], 1)  # (T,3,3) rows = axes


def bone_dirs(P, score, thr=0.4):
    """Unit bone vectors in camera frame and body frame, plus validity mask. Shapes (T,8,3),(T,8,3),(T,8)."""
    R = body_frame(P)
    V = np.stack([P[:, j] - P[:, i] for i, j in BONES.values()], 1)
    V /= np.linalg.norm(V, axis=2, keepdims=True) + 1e-8
    Vb = np.einsum("tij,tbj->tbi", R, V)
    M = np.stack([(score[:, i] > thr) & (score[:, j] > thr) for i, j in BONES.values()], 1)
    return V, Vb, M


def load_signals(npz):
    import os
    from pathlib import Path
    if os.environ.get("AQA_POSE") == "mb":  # step-2 ablation: MotionBERT temporal lifting (same units on all axes)
        mb = Path(str(npz).replace("/s2_pose/", "/s2_pose_mb/"))
        d = np.load(mb)
        P = d["P"].astype(np.float64); sc = d["score"]
        V, Vb, M = bone_dirs(P, sc)
        return dict(t=d["t"].astype(np.float64), P=P, V=V, Vb=Vb, M=M, score=sc, zscale=1.0, bone_cv=float(d["upperarm_cv"]))
    d = np.load(npz)
    k3, sc = d["k3d"][:, :17].astype(np.float64), d["score"][:, :17]
    a, cv = calibrate_depth(k3, sc)
    P = to_metric(k3, a)
    import os
    if os.environ.get("AQA_NODEPTH") == "1":  # ablation: drop depth, keep the model's x/y only
        P[..., 2] = 0.0
    V, Vb, M = bone_dirs(P, sc)
    return dict(t=d["t"].astype(np.float64), P=P, V=V, Vb=Vb, M=M, score=sc, zscale=a, bone_cv=cv)
