import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study"))
from common import grade  # noqa: E402
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "src")
from common import ROOT
from eval_annotations import system
from sklearn.metrics import roc_auc_score
A = json.loads((ROOT / "annotations/annotations_v1_001.json").read_text())["labels"]
H = {tuple(k.split("__")): v["v"] for k, v in A.items()}
sysd = system("outputs/s5a_stl_cal.json", "qwen3.8_v2")
R = {(x["rule_id"], x["count"]): x for x in json.loads((ROOT / "rules/rules_v1_cal.json").read_text())["instances"]}
S = {v: {(e["rule_id"], e["count"]): e for e in ev} for v, ev in json.loads((ROOT / "outputs/s5a_stl_cal.json").read_text()).items()}
ks = [k for k in H if sysd.get(k, (None, None))[1] is not None]
y = [1 if H[k] == "F" else 0 for k in ks]; s = [-sysd[k][1] for k in ks]
print(f"AUROC of -rho for predicting human 'F' (threshold-free): {roc_auc_score(y, s):.3f}  (n={len(ks)}, positives={sum(y)})")
# best global threshold on rho (in-sample, upper bound) and leave-one-video-out
vids = sorted({k[0] for k in ks})
def bal(th, kk):
    yy = [H[k] == "F" for k in kk]; pp = [sysd[k][1] <= th for k in kk]
    tpr = np.mean([p for p, t in zip(pp, yy) if t]) if any(yy) else np.nan
    tnr = np.mean([not p for p, t in zip(pp, yy) if not t])
    return np.nanmean([tpr, tnr]), np.mean([p == t for p, t in zip(pp, yy)])
grid = np.arange(-6, 2.01, 0.25)
b = max(grid, key=lambda th: bal(th, ks)[0]); print(f"in-sample best rho threshold {b:+.2f}: bal.acc {bal(b, ks)[0]*100:.1f}% acc {bal(b, ks)[1]*100:.1f}%")
preds = {}
for v in vids:
    tr = [k for k in ks if k[0] != v]; te = [k for k in ks if k[0] == v]
    th = max(grid, key=lambda t: bal(t, tr)[0])
    for k in te: preds[k] = sysd[k][1] <= th
yy = [H[k] == "F" for k in ks]; pp = [preds[k] for k in ks]
tpr = np.mean([p for p, t in zip(pp, yy) if t]); tnr = np.mean([not p for p, t in zip(pp, yy) if not t])
print(f"leave-one-video-out threshold: bal.acc {(tpr+tnr)/2*100:.1f}% acc {np.mean([p==t for p,t in zip(pp,yy)])*100:.1f}%")
# human F-rate per video vs teacher
fr = defaultdict(list)
for k, v in H.items(): fr[k[0]].append(v == "F")
print("human F-rate per video:", {v: f"{np.mean(x)*100:.0f}%" for v, x in sorted(fr.items(), key=lambda kv: -grade(kv[0]))})
sfr = defaultdict(list)
for k in H:
    if k in sysd: sfr[k[0]].append(sysd[k][0] == "F")
print("system F-rate per video:", {v: f"{np.mean(x)*100:.0f}%" for v, x in sorted(sfr.items(), key=lambda kv: -grade(kv[0]))})
# worst disagreements: human T, very negative rho
print("\nhuman=T but system strongly F:")
bad = sorted([k for k in ks if H[k] == "T" and sysd[k][0] == "F"], key=lambda k: sysd[k][1])[:10]
for k in bad:
    r = R[(k[1], k[2])]; e = S[k[0]][(k[1], k[2])]
    atoms = [(p.get("signal"), p.get("args"), p.get("op"), p.get("value")) if "any_of" not in p else ("any_of",) for p in r["predicates"]]
    print(f"  {k[0]} {k[2]} {k[1]} rho={sysd[k][1]:+.2f} | {r['text'].strip()[:24]} | measured={e.get('measured')} | {atoms}")
