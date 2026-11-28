"""S2b (step 2): temporal 2D->3D lifting with MotionBERT (DSTformer, global_lite checkpoint).

Input : our RTMW 2D whole-body keypoints (15 fps) -> H36M-17, linearly upsampled to 30 fps.
Model : MotionBERT FT_MB_lite_MB_ft_h36m_global_lite (in-the-wild config), 243-frame clips, flip TTA.
Output: outputs/s2_pose_mb/<video>.npz with t (15 fps, same as S2), P (T,17,3) in COCO-17 order
        (x right, y UP, z depth; same units on all axes -> no depth-scale calibration), score (T,17).
Ref   : Zhu et al., MotionBERT: A Unified Perspective on Learning Human Motion Representations, ICCV 2023.
"""
import os
import argparse, sys, time
from functools import partial
from pathlib import Path
import numpy as np, torch, torch.nn as nn

MB = Path(os.environ.get("AQA_DATA", "data"), "aqa_v2/third_party/MotionBERT")
sys.path.insert(0, str(MB))
from lib.utils.tools import get_config          # noqa: E402
from lib.utils.learning import load_backbone    # noqa: E402
from lib.utils.utils_data import flip_data      # noqa: E402

ROOT = Path(os.environ.get("AQA_DATA", "data"), "aqa_v2")
DUPS = {"R30", "R31", "R32"}


def coco_to_h36m(k, s):
    """k: (T,133,2) RTMW whole-body 2D, s: (T,133). Returns (T,17,3) [x,y,conf] in H36M order."""
    T = k.shape[0]; y = np.zeros((T, 17, 3), np.float32)
    J = lambda i: np.concatenate([k[:, i], s[:, i:i + 1]], 1)
    mid = lambda a, b: (J(a) + J(b)) / 2
    hip, neck, nose = mid(11, 12), mid(5, 6), J(0)
    head = nose.copy(); head[:, :2] = nose[:, :2] + 0.5 * (nose[:, :2] - neck[:, :2])  # approx. head top
    y[:, 0] = hip; y[:, 1] = J(12); y[:, 2] = J(14); y[:, 3] = J(16)
    y[:, 4] = J(11); y[:, 5] = J(13); y[:, 6] = J(15)
    y[:, 7] = (hip + neck) / 2; y[:, 8] = neck; y[:, 9] = nose; y[:, 10] = head
    y[:, 11] = J(5); y[:, 12] = J(7); y[:, 13] = J(9); y[:, 14] = J(6); y[:, 15] = J(8); y[:, 16] = J(10)
    return y


H36M_TO_COCO = {0: 9, 1: 9, 2: 9, 3: 10, 4: 10, 5: 11, 6: 14, 7: 12, 8: 15, 9: 13, 10: 16,
                11: 4, 12: 1, 13: 5, 14: 2, 15: 6, 16: 3}


def crop_scale(m):
    """Normalise one clip's 2D to [-1,1] by its bounding box (as in MotionBERT's wild inference)."""
    v = m[m[..., 2] > 0][:, :2]
    xmin, ymin = v.min(0); xmax, ymax = v.max(0)
    sc = max(xmax - xmin, ymax - ymin)
    out = m.copy()
    out[..., :2] = ((m[..., :2] - [(xmin + xmax - sc) / 2, (ymin + ymax - sc) / 2]) / sc - 0.5) * 2
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--clip", type=int, default=243)
    a = ap.parse_args()
    args = get_config(str(MB / "configs/pose3d/MB_ft_h36m_global_lite.yaml"))
    model = load_backbone(args)
    ck = torch.load(MB / "checkpoint/mb_lite.bin", map_location="cpu")
    model.load_state_dict({k.replace("module.", ""): v for k, v in ck["model_pos"].items()}, strict=True)
    model = model.cuda().eval()
    out = ROOT / "outputs/s2_pose_mb"; out.mkdir(parents=True, exist_ok=True)
    for f in sorted((ROOT / "outputs/s2_pose").glob("*.npz")):
        v = f.stem
        if v in DUPS or (a.only and v not in a.only) or (out / f"{v}.npz").exists():
            continue
        t0 = time.time()
        d = np.load(f); t = d["t"].astype(np.float64)
        k = d["k2d"].astype(np.float32); s = d["score"].astype(np.float32)
        bad = ~np.isfinite(k).all((1, 2)); k[bad] = 0; s[bad] = 0
        h = coco_to_h36m(k, s)                                   # (T,17,3) @15 fps
        t30 = np.arange(t[0], t[-1] + 1e-9, 1 / 30)             # upsample to 30 fps
        h30 = np.stack([np.stack([np.interp(t30, t, h[:, j, c]) for c in range(3)], -1) for j in range(17)], 1)
        preds = []
        with torch.no_grad():
            for st in range(0, len(t30), a.clip):
                clip = crop_scale(h30[st:st + a.clip])
                x = torch.from_numpy(clip[None]).float().cuda()
                p = (model(x) + flip_data(model(flip_data(x)))) / 2.0
                preds.append(p[0].cpu().numpy())
        P30 = np.concatenate(preds)                              # (T30,17,3) H36M, x right, y down
        P30 = P30 - P30[:, :1]                                   # root-relative
        P = np.stack([np.stack([np.interp(t, t30, P30[:, j, c]) for c in range(3)], -1) for j in range(17)], 1)
        C = np.zeros((len(t), 17, 3), np.float32); S = np.zeros((len(t), 17), np.float32)
        for ci, hi in H36M_TO_COCO.items():
            C[:, ci] = P[:, hi]
        S[:] = s[:, :17]
        C[..., 1] *= -1                                          # y up
        bl = np.linalg.norm(C[:, 7] - C[:, 5], axis=1)           # upper-arm length stability (diagnostic)
        np.savez_compressed(out / f"{v}.npz", t=t, P=C, score=S, upperarm_cv=bl.std() / bl.mean())
        print(f"{v}: {len(t)} frames, {time.time()-t0:.1f}s, upper-arm length CV {bl.std()/bl.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
