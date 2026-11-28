import json, sys, numpy as np
from scipy.stats import spearmanr, mannwhitneyu
R = json.load(open(sys.argv[1])); sig = lambda x: 1/(1+np.exp(-x))
rows = []
for k, v in R.items():
    rr = [r for r in v["rules"] if r["verdict"] in ("T","F") and r["rho"] is not None]
    if not rr: continue
    c = float(np.mean([sig(r["rho"]/.5) for r in rr])); L = v["labels"]
    rows.append(dict(k=k, ex=v["exercise"], comp=c, pass_rate=float(np.mean([r["verdict"]=="T" for r in rr])), form=L["form"], praise=L["praise"], effort=L["effort"], n=len(rr)))
def auc(pos, neg):
    if not len(pos) or not len(neg): return None
    return float(mannwhitneyu(pos, neg).statistic / (len(pos)*len(neg)))
y = np.array([r["form"]>0 for r in rows]); c = np.array([r["comp"] for r in rows])
out = dict(n_bouts=len(rows), n_corrected=int(y.sum()), auc_violation_vs_correction=auc(1-c[y], 1-c[~y]))
ps = np.array([r["praise"]/(r["praise"]+r["form"]) if r["praise"]+r["form"] else np.nan for r in rows]); m = ~np.isnan(ps)
out["rho_compliance_vs_praise_share"] = float(spearmanr(c[m], ps[m])[0]); out["n_praise_share"] = int(m.sum())
per = {}
for ex in sorted({r["ex"] for r in rows}):
    I = [i for i, r in enumerate(rows) if r["ex"] == ex]; yy = y[I]; cc = c[I]
    per[ex] = dict(n=len(I), corrected=int(yy.sum()), mean_comp=float(cc.mean()), auc=auc(1-cc[yy], 1-cc[~yy]))
out["per_exercise"] = per
json.dump(dict(summary=out, rows=rows), open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=1))
