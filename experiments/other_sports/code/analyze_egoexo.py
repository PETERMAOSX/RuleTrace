import json, sys, numpy as np
from scipy.stats import spearmanr, mannwhitneyu
R = json.load(open(sys.argv[1])); sig = lambda x: 1 / (1 + np.exp(-x))
def kappa(a, b):
    a, b = np.array(a), np.array(b); po = np.mean(a == b); pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else None
pairs_sys, pairs_hum, sc_v, sc_y, comp, qs = [], [], [], [], [], []
per = {}
for k, v in R.items():
    A = v["ann"]
    for r in v["rules"]:
        i = r["kp"]
        labs = [a["kpv"][i] for a in A if i < len(a["kpv"])]
        if not labs: continue
        if r["verdict"] in ("T", "F") and r["rho"] is not None:
            for l in labs:
                pairs_sys.append((r["verdict"] == "T", l)); sc_v.append(-r["rho"]); sc_y.append(not l)
                per.setdefault(v["action"], []).append((-r["rho"], not l))
        if len(labs) >= 2: pairs_hum.append((labs[0], labs[1]))
    us = [sig(r["rho"] / .5) for r in v["rules"] if r["rho"] is not None]
    if us: comp.append(np.mean(us)); qs.append(np.mean([a["score"] for a in A]))
sc_v, sc_y = np.array(sc_v), np.array(sc_y)
auc = lambda s, y: float(mannwhitneyu(s[y], s[~y]).statistic / (y.sum() * (~y).sum())) if y.any() and (~y).any() else None
out = dict(n_instances=len(R), n_pairs=len(pairs_sys), false_rate=float(sc_y.mean()),
           auc_violation_vs_annotator_false=auc(sc_v, sc_y),
           kappa_system_annotator=kappa([p[0] for p in pairs_sys], [p[1] for p in pairs_sys]),
           kappa_annotator_annotator=kappa([p[0] for p in pairs_hum], [p[1] for p in pairs_hum]), n_human_pairs=len(pairs_hum),
           agree_system=float(np.mean([p[0] == p[1] for p in pairs_sys])), agree_human=float(np.mean([p[0] == p[1] for p in pairs_hum])),
           rho_compliance_quality=float(spearmanr(comp, qs)[0]), n_quality=len(qs))
out["per_action_auc"] = {a: auc(np.array([x[0] for x in z]), np.array([x[1] for x in z])) for a, z in per.items()}
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[2], "w"), indent=1)
