import numpy as np, pickle, glob, json, os
from scipy.stats import spearmanr
D = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/finediving")
A = pickle.load(open(f"{D}/fine-grained_annotation_aqa.pkl", "rb")); TE = pickle.load(open(f"{D}/test_split.pkl", "rb"))
dd = np.array([A[k][2] for k in TE], float)
out = {}
for d in sorted(glob.glob(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/baselines/FineDiving_fs/exp/TSA/FineDiving/n*_s*"))):
    p, t = np.load(d + "/pred.npy").ravel(), np.load(d + "/true.npy").ravel()
    if len(p) != len(dd): print(d, "len mismatch", len(p)); continue
    assert np.allclose(t, [A[k][1] for k in TE], atol=1e-3)
    out[os.path.basename(d)] = (spearmanr(p, t)[0], spearmanr(p / dd, t / dd)[0])
by = {}
for k, (a, b) in out.items(): by.setdefault(k.split("_")[0], []).append((a, b))
for n in ("n25", "n50", "n100", "n200"):
    v = np.array(by[n]); print(n, "best-epoch total %.2f±%.2f  exec %.2f±%.2f" % (v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean(), v[:, 1].std()), len(v))
print("DD-only total rho %.3f" % spearmanr(dd, [A[k][1] for k in TE])[0])
m = np.array(["ynchron" not in k[0] for k in TE]); print("individual dives in test:", m.sum())
by2 = {}
for d in sorted(glob.glob(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/baselines/FineDiving_fs/exp/TSA/FineDiving/n*_s*"))):
    p, t = np.load(d + "/pred.npy").ravel()[m], np.load(d + "/true.npy").ravel()[m]; q = dd[m]
    by2.setdefault(os.path.basename(d).split("_")[0], []).append((spearmanr(p, t)[0], spearmanr(p / q, t / q)[0]))
for n in ("n25", "n50", "n100", "n200"):
    v = np.array(by2[n]); print("individual", n, "total %.2f±%.2f  exec %.2f±%.2f" % (v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean(), v[:, 1].std()))
print("DD-only individual %.3f" % spearmanr(dd[m], np.array([A[k][1] for k in TE])[m])[0])
