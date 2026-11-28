"""E1 table: all methods vs teacher on the same n=28 set, SRCC with 2000x bootstrap 95% CI."""
import json
import numpy as np
from scipy.stats import spearmanr, kendalltau
from common import ROOT, grade
from s6_score import EXCLUDE


def boot(t, x, n=2000, seed=0):
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        i = rng.integers(0, len(t), len(t))
        if len(set(t[i])) > 2:
            bs.append(spearmanr(t[i], x[i])[0])
    return np.percentile(bs, [2.5, 97.5])


def main():
    S = json.loads((ROOT / "outputs/s6_scores.json").read_text())["scores"]
    vids = sorted(S)
    t = np.array([grade(v) for v in vids])
    meth = {}
    b0, b0_fail = [], 0
    for v in vids:
        sc = []
        for f in sorted((ROOT / "outputs/base_mllm_direct" / v).glob("e*.json")):
            d = json.loads(f.read_text())
            if isinstance(d.get("score"), (int, float)):
                sc.append(d["score"])
            else:
                b0_fail += 1
        b0.append(np.mean(sc))
    meth["B0 MLLM direct (images + PDF text)"] = np.array(b0)
    for k, name in [("form", "Form similarity (template)"), ("rhythm", "Rhythm"), ("rule", "Rule compliance (STL + visual)"), ("total", "Total (fixed weights)")]:
        meth[name] = np.array([S[v][k] for v in vids])
    rows = []
    for name, x in meth.items():
        r, p = spearmanr(t, x); tau = kendalltau(t, x)[0]; lo, hi = boot(t, x)
        rows.append(dict(method=name, srcc=round(r, 3), ci=[round(lo, 2), round(hi, 2)], p=float(p), kendall=round(tau, 3)))
        print(f"{name:38s} SRCC {r:.3f} [{lo:.2f}, {hi:.2f}] p={p:.2g} tau={tau:.3f}")
    print(f"n={len(vids)}; B0 parse failures {b0_fail}; B0 score range {min(b0):.1f}-{max(b0):.1f}, std {np.std(b0):.2f}")
    # B0 discrimination: how many distinct per-eight scores
    allsc = [json.loads(f.read_text()).get("score") for v in vids for f in (ROOT / "outputs/base_mllm_direct" / v).glob("e*.json")]
    vals, cnt = np.unique([s for s in allsc if s is not None], return_counts=True)
    print("B0 per-eight score histogram:", dict(zip(vals.tolist(), cnt.tolist())))
    (ROOT / "outputs/e1_table.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
