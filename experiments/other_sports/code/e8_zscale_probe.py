import os
import numpy as np, glob, sys
B = [(11,13),(13,15),(12,14),(14,16),(5,7),(7,9),(6,8),(8,10),(5,6),(11,12),(5,11),(6,12)]
def zscale(K3, S, grid=np.r_[0, np.logspace(0, 3.5, 36)]):
    good = (S[:, [5, 6, 11, 12, 13, 14, 15, 16]] > 0.3).all(1)
    if good.sum() < 8: return np.nan, None
    X = K3[good]; out = []
    for s in grid:
        Y = X.copy(); Y[..., 2] *= s
        L = np.stack([np.linalg.norm(Y[:, a] - Y[:, b], axis=1) for a, b in B], 1)
        out.append(np.mean(L.std(0) / (L.mean(0) + 1e-8)))
    out = np.array(out); return grid[np.argmin(out)], out
fs = sorted(glob.glob(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/pose_fd_tta/*.npz")))[::60]
for f in fs[:25]:
    z = np.load(f); s, o = zscale(z["k3d"].astype(float), z["score"])
    if o is None: print(f.split("/")[-1], "few good"); continue
    print(f.split("/")[-1], "s*=%.0f  cv(s=0)=%.3f  cv(s*)=%.3f" % (s, o[0], o.min()))
