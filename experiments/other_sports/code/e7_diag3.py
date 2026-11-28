import sys, os, json, numpy as np, glob
sys.path.insert(0, os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/code/e3")); os.environ.setdefault("FD_ROOT", os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/finediving/"))
import dive_eval as E
from safe_pkl import load
keys = [k for k in load(E.D + "test_split.pkl") if "ynchron" not in k[0]]
def stats(pdir):
    acc = {ph: [] for ph in ("takeoff", "flight", "pre_entry")}; trk = {ph: [] for ph in acc}; gate = {ph: [] for ph in acc}; gate2 = {ph: [] for ph in acc}
    for a, b in keys:
        f = f"{pdir}/{a}__{b}.npz"
        if not os.path.exists(f): continue
        z = np.load(f); S = z["score"]; T = z["track"]; lab = E.FINE[(a, b)]["frames_labels"]; n = min(len(lab), len(S))
        ph = E.phases(lab[:n]); S = S[:n]; T = T[:n]
        for p in acc:
            m = ph[p]
            if not m.any(): continue
            t = S[m][:, [5, 6, 11, 12]]
            acc[p].append(t.min(1).mean()); trk[p].append(np.mean(T[m] % 10 == 1))
            gate[p].append(np.median(t.min(1)) >= E.VIS)
            gate2[p].append(np.median(np.minimum(t[:, :2].max(1), t[:, 2:].max(1))) >= E.VIS)
    for p in acc: print(pdir.split("/")[-1], p, "n=%d torso_min_conf=%.2f det_frac=%.2f pass_gate(all4)=%.2f pass_gate(best side)=%.2f" % (len(acc[p]), np.mean(acc[p]), np.mean(trk[p]), np.mean(gate[p]), np.mean(gate2[p])))
K=set(x[:-4] for x in os.listdir(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/pose_fd_tta"))); keys=[k for k in keys if "%s__%s"%k in K]
stats(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/pose_fd")); stats(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/pose_fd_tta"))
