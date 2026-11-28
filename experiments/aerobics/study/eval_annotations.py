"""E2/E3: system per-rule verdicts vs blind human annotation (annotator 001)."""
import json, sys
from collections import Counter, defaultdict
import numpy as np
from common import ROOT

ANN = ROOT / "annotations/annotations_v1_001.json"


def kappa(a, b, labs):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def visual(tag):
    d = {}
    for f in (ROOT / "outputs/s5b" / tag).glob("*/e*.json"):
        for x in json.loads(f.read_text()).get("visual_checks", []):
            if isinstance(x, dict):
                d[(f.parent.name, x.get("rule_id"), x.get("count"))] = x.get("verdict")
    return d


def system(stl_file, vis_tag):
    S = json.loads((ROOT / stl_file).read_text()); V = visual(vis_tag)
    out = {}
    for v, ev in S.items():
        for e in ev:
            k = (v, e["rule_id"], e["count"]); verd = e["verdict"]
            if verd == "visual":
                verd = V.get(k, "?") if V.get(k) in ("T", "F", "?") else "?"
            out[k] = (verd, e.get("rho"))
    return out


def evaluate(name, sysd, H, verbose=False):
    keys = [k for k in H if k in sysd]
    hv = [H[k] for k in keys]; sv = [sysd[k][0] for k in keys]
    cov = np.mean([s in ("T", "F") for s in sv])
    kk = [i for i, s in enumerate(sv) if s in ("T", "F")]
    h2 = [hv[i] for i in kk]; s2 = [sv[i] for i in kk]
    acc = np.mean([a == b for a, b in zip(h2, s2)])
    tpr = np.mean([s == "F" for h, s in zip(h2, s2) if h == "F"])   # error recall
    tnr = np.mean([s == "T" for h, s in zip(h2, s2) if h == "T"])
    prec = np.mean([h == "F" for h, s in zip(h2, s2) if s == "F"]) if "F" in s2 else float("nan")
    f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr > 0 else 0
    # all-instance accuracy: abstention on a labelled item counts as wrong
    acc_all = np.mean([a == b for a, b in zip(hv, sv)])
    print(f"{name:34s} n={len(keys)} cov {cov*100:5.1f}% | acc {acc*100:5.1f}% (all-inst {acc_all*100:5.1f}%) | bal.acc {(tpr+tnr)/2*100:5.1f}% "
          f"| error recall {tpr*100:5.1f}% precision {prec*100:5.1f}% F1 {f1:.2f} | kappa {kappa(h2, s2, ['T','F']):.2f}")
    if verbose:
        print("   confusion (human,system):", dict(Counter(zip(hv, sv))))
    return keys, hv, sv


def main():
    A = json.loads(ANN.read_text())["labels"]
    H, SEG = {}, {}
    for k, lab in A.items():
        v, r, c = k.split("__")
        H[(v, r, c)] = lab["v"]; SEG[(v, r, c)] = lab.get("s")
    print("human labels:", dict(Counter(H.values())), "| beat captures correct movement:",
          f"{sum(s=='Y' for s in SEG.values())}/{len(SEG)}")
    bysv = defaultdict(list)
    for (v, r, c), s in SEG.items():
        bysv[v].append(s == "Y")
    print("   per video:", {v: f"{sum(x)}/{len(x)}" for v, x in sorted(bysv.items())})
    print()
    keys, hv, sv = evaluate("Ours (STL calibrated + MLLM v2)", system("outputs/s5a_stl_cal.json", "qwen3.8_v2"), H, True)
    evaluate("Ours, MLLM visual prompt v1", system("outputs/s5a_stl_cal.json", "qwen3.8"), H)
    evaluate("Ablation: STL uncalibrated", system("outputs/s5a_stl_uncal.json", "qwen3.8_v2"), H)
    evaluate("Ablation: STL 2D (no depth)", system("outputs/_abl_2d.json", "qwen3.8_v2"), H)
    evaluate("Ablation: no DTW (music grid)", system("outputs/s5a_stl_cal_nodtw.json", "qwen3.8_v2"), H)
    for t in (10, 20, 25):
        evaluate(f"Ablation: default tol {t} deg", system(f"outputs/_abl_tol{t}.json", "qwen3.8_v2"), H)
    # only items with a measured verdict vs visual-only
    sysd = system("outputs/s5a_stl_cal.json", "qwen3.8_v2")
    S = json.loads((ROOT / "outputs/s5a_stl_cal.json").read_text())
    kind = {(v, e["rule_id"], e["count"]): ("visual" if e["verdict"] == "visual" else "measured") for v, ev in S.items() for e in ev}
    for kd in ("measured", "visual"):
        sub = {k: H[k] for k in H if kind.get(k) == kd}
        if sub:
            evaluate(f"  subset: {kd} items", sysd, sub)
    # risk-coverage: abstain on low |rho| (STL items)
    print("\nrisk-coverage (abstain when |rho| < t, measured items):")
    meas = [(H[k], sysd[k][0], abs(sysd[k][1])) for k in H if k in sysd and sysd[k][1] is not None and sysd[k][0] in "TF"]
    for t in (0, 0.25, 0.5, 1.0, 1.5):
        kept = [(h, s) for h, s, r in meas if r >= t]
        if kept:
            print(f"   t={t:4.2f} coverage {len(kept)/len(meas)*100:5.1f}%  error {np.mean([h != s for h, s in kept])*100:5.1f}%")
    # disagreements by rule
    dis = defaultdict(lambda: [0, 0, 0])
    for k in H:
        if k in sysd and sysd[k][0] in "TF":
            r = k[1].rstrip("m"); dis[r][0] += 1
            if H[k] == "T" and sysd[k][0] == "F": dis[r][1] += 1
            if H[k] == "F" and sysd[k][0] == "T": dis[r][2] += 1
    print("\nrules with most disagreement (n, system-too-strict, system-missed-error):")
    for r, (n, fp, fn) in sorted(dis.items(), key=lambda kv: -(kv[1][1] + kv[1][2]) / kv[1][0])[:12]:
        print(f"   {r}: n={n} strict={fp} missed={fn}")


if __name__ == "__main__":
    main()
