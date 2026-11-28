"""Agreement of the MLLM judge with EgoExo annotators (test split), on all key points and on the audited-measurable subset.
Usage: python analyze_mllm_egoexo.py <dump_meta.json> <mllm.jsonl> <rules_egoexo_audited.json> <out.json>"""
import json, sys, numpy as np
from scipy.stats import spearmanr
META = json.load(open(sys.argv[1]))["meta"]; L = [json.loads(l) for l in open(sys.argv[2])]; A = json.load(open(sys.argv[3]))
def kappa(a, b):
    a, b = np.array(a, float), np.array(b, float); po = np.mean(a == b); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else None
out = {}
for subset in ("all", "measurable"):
    pr, ok_inst, ps, hs = [], 0, [], []
    for r in L:
        if not isinstance(r.get("kp"), list): continue
        ok_inst += 1; m = META[r["key"]]
        for i, p in enumerate(r["kp"]):
            if subset == "measurable" and (i >= len(A[r["action"]]["items"]) or not A[r["action"]]["items"][i]["predicates"]): continue
            for an in m["ann"]:
                if i < len(an["kpv"]) and isinstance(p, bool): pr.append((p, an["kpv"][i]))
        if subset == "all" and isinstance(r.get("score"), (int, float)): ps.append(r["score"]); hs.append(np.mean([an["score"] for an in m["ann"]]))
    y = np.array([q[1] for q in pr]); p = np.array([q[0] for q in pr])
    out[subset] = dict(n_instances=ok_inst, n_pairs=len(pr), pred_true_rate=float(p.mean()), human_true_rate=float(y.mean()),
                       kappa=kappa(p, y), agree=float(np.mean(p == y)), balanced_acc=float((np.mean(p[y]) + np.mean(~p[~y])) / 2))
    if ps: out[subset].update(rho_score=float(spearmanr(ps, hs)[0]), score_hist={str(k): int(v) for k, v in zip(*np.unique(ps, return_counts=True))})
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[4], "w"), indent=1)
