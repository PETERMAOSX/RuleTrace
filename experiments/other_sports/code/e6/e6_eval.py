import os
import json, numpy as np
from scipy.stats import spearmanr
from scipy.io import loadmat
X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds")
def load(d): return {j["key"]: j["score"] for j in map(json.loads, open(f"{X}/e6/mllm_{d}.jsonl"))}
def boot(p, y, n=2000):
    r = np.random.default_rng(0); idx = np.arange(len(p)); v = []
    for _ in range(n):
        s = r.choice(idx, len(idx)); v.append(spearmanr(p[s], y[s])[0])
    return np.nanpercentile(v, [2.5, 97.5])
lab = {}
A = json.load(open(f"{X}/code/mtlaqa_ann.json")); lab["mtlaqa"] = {k: v["final_score"] / v["difficulty"] for k, v in A.items() if v["test"]}
L = [v for k, v in loadmat(f"{X}/data/aqa7/AQA-7/Split_4/split_4_test_list.mat").items() if not k.startswith("__")][0]
for sp, c in (("diving", 1), ("gym_vault", 2)): lab["aqa7_" + sp] = {f"{sp}__{int(i):03d}": s for cc, i, s in L if int(cc) == c}
S = [v for k, v in loadmat(f"{X}/data/unlv/figure_skating/figure_skating_scores.mat").items() if not k.startswith("__")][0].ravel()
lab["unlv"] = {f"{i:03d}": S[i - 1] for i in range(101, 172)}
lab["fisv"] = {l.split()[0]: float(l.split()[1]) for l in open(f"{X}/data/fisv/test_dataset.txt") if l.strip()}
for d in ["mtlaqa", "aqa7_diving", "aqa7_gym_vault", "unlv", "fisv"]:
    P = load(d); ks = [k for k in lab[d] if k in P]; ok = [k for k in ks if isinstance(P[k], (int, float))]
    p = np.array([P[k] for k in ok], float); y = np.array([lab[d][k] for k in ok], float)
    print(d, "n=%d valid=%d" % (len(ks), len(ok)), "rho=%.3f" % spearmanr(p, y)[0], "CI=[%.2f,%.2f]" % tuple(boot(p, y)), "uniq=%d" % len(set(p)), "mode=%s(%.0f%%)" % (max(set(p), key=list(p).count), 100 * max(list(p).count(v) for v in set(p)) / len(p)))
