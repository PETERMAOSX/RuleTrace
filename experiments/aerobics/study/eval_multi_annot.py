"""Test set (annot kit v2): inter-annotator agreement (001, 003a, 003b), per-video violation rates vs teacher,
system agreement with each annotator and with majority vote, AUROC of robustness."""
import json, itertools
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from common import ROOT, grade
from eval_annotations import system, kappa

man = {it["id"]: it for it in json.loads((ROOT / "annotations/manifest_v2.json").read_text())["items"]}
ANN = {a: json.loads((ROOT / f"annotations/annotations_v2_{a}.json").read_text())["labels"] for a in ("001", "002", "003")}
test = [k for k in man if man[k]["set"] == "test"]
lab = {a: {k: ANN[a][k]["v"] for k in test if k in ANN[a]} for a in ANN}
print("violation rate on test (n=240):", {a: f"{sum(v=='F' for v in L.values())}/{len(L)}" for a, L in lab.items()},
      "| '?':", {a: sum(v == '?' for v in L.values()) for a, L in lab.items()})
print("\npairwise agreement on test items (excluding '?'):")
for a, b in itertools.combinations(ANN, 2):
    ks = [k for k in test if lab[a].get(k) in "TF" and lab[b].get(k) in "TF"]
    x, y = [lab[a][k] for k in ks], [lab[b][k] for k in ks]
    print(f"  {a} vs {b}: n={len(ks)} agree {np.mean([p == q for p, q in zip(x, y)])*100:.1f}%  Cohen kappa {kappa(x, y, ['T','F']):.2f}")
# Fleiss kappa (3 raters, T/F)
ks3 = [k for k in test if all(lab[a].get(k) in "TF" for a in ANN)]
M = np.array([[sum(lab[a][k] == c for a in ANN) for c in "TF"] for k in ks3]); n = 3
P = ((M * (M - 1)).sum(1) / (n * (n - 1))).mean(); pj = M.sum(0) / M.sum(); Pe = (pj ** 2).sum()
print(f"  Fleiss kappa (3 raters, n={len(ks3)}): {(P - Pe) / (1 - Pe):.2f}")
# per-video violation rate vs teacher (each annotator)
print("\nper-video violation rate vs teacher score:")
vids = sorted({k.split("__")[0] for k in test}, key=lambda v: -grade(v))
for a in ANN:
    fr = [np.mean([lab[a].get(k) == "F" for k in test if k.startswith(v)]) for v in vids]
    print(f"  {a}: " + " ".join(f"{v.split('_')[1]}({v.split('_')[2]}):{f*100:.0f}%" for v, f in zip(vids, fr)),
          f"| Spearman with teacher {spearmanr([grade(v) for v in vids], [-f for f in fr])[0]:.2f}")
# system vs annotators
sd = system("outputs/s5a_stl_cal.json", "qwen3.8_v3")
def sysk(k):
    v, r, c = k.split("__"); return sd.get((v, r, c), ("?", None))
print("\nsystem vs annotators (test items; system abstentions excluded from kappa, reported as coverage):")
maj = {}
for k in test:
    vs = [lab[a].get(k) for a in ANN if lab[a].get(k) in "TF"]
    if len(vs) == 3: maj[k] = Counter(vs).most_common(1)[0][0]
for name, L in list(lab.items()) + [("majority(3)", maj)]:
    ks = [k for k in L if L[k] in "TF"]
    cov = np.mean([sysk(k)[0] in "TF" for k in ks])
    kk = [k for k in ks if sysk(k)[0] in "TF"]
    h, s = [L[k] for k in kk], [sysk(k)[0] for k in kk]
    tpr = np.mean([q == "F" for p, q in zip(h, s) if p == "F"]) if "F" in h else float("nan")
    tnr = np.mean([q == "T" for p, q in zip(h, s) if p == "T"])
    rk = [k for k in ks if sysk(k)[1] is not None]
    auc = roc_auc_score([L[k] == "F" for k in rk], [-sysk(k)[1] for k in rk]) if any(L[k] == "F" for k in rk) else float("nan")
    print(f"  {name:12s} n={len(ks)} F={sum(L[k]=='F' for k in ks):3d} cov {cov*100:.0f}% agree {np.mean([p==q for p,q in zip(h,s)])*100:.1f}% "
          f"bal.acc {(tpr+tnr)/2*100:.1f}% kappa {kappa(h, s, ['T','F']):.2f} AUROC(rho) {auc:.2f}")
# beat-capture check
print("\nbeat captures intended movement:", {a: f"{sum(ANN[a][k]['s']=='Y' for k in test if k in ANN[a])}/{len(test)}" for a in ANN})
