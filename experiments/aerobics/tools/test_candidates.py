"""Test alternative compilations of an ambiguous rule on the perfect-score videos."""
import json, numpy as np, sys
sys.path.insert(0, "src")
from common import ROOT
from posefeat import load_signals
from s5_stl import Signals, formula_rho
from s4_expand import mirror_pred

D = {}
for x in json.load(open("rules/rules_v1_draft.json"))["instances"]:
    if x["side"] == "front": D.setdefault(x["src_item"], dict(predicates=x["predicates"]))
A = json.load(open("outputs/s3_alignment.json"))["videos"]
arms = lambda i: [p for p in D[i]["predicates"] if p["signal"] in ("elev", "joint", "between") and ("arm" in p["args"][0] or "elbow" in p["args"][0])]
legs = lambda i: [p for p in D[i]["predicates"] if p not in arms(i)]
cand = {
    "mirror_of_b2 (current)": [mirror_pred(p) for p in D[28]["predicates"] + D[29]["predicates"]],
    "mirror_of_b3": [mirror_pred(p) for p in D[30]["predicates"] + D[31]["predicates"]],
    "same_as_b2": D[28]["predicates"] + D[29]["predicates"],
    "same_as_b1": D[26]["predicates"] + D[27]["predicates"],
    "mirror_of_b1": [mirror_pred(p) for p in D[26]["predicates"] + D[27]["predicates"]],
}
for k in cand:  # fill tolerance
    cand[k] = [dict(p, tol=p.get("tol") or 15) if p.get("op") == "approx" else p for p in cand[k]]
vids = ["R03", "R05", "R06", "R04"]
for name, preds in cand.items():
    out = []
    for v in vids:
        sg = Signals(load_signals(ROOT / f"outputs/s2_pose/{v}.npz"))
        cs = {c["count"]: c for c in A[v]["counts"]}
        for cnt, pr in [("11-4", preds), ("15-4", [mirror_pred(p) for p in preds])]:
            c = cs[cnt]; m = (sg.t >= c["start"]) & (sg.t < c["end"])
            rr, _ = formula_rho(sg, pr, m)
            out.append(np.nanmax(rr) if (~np.isnan(rr)).any() else np.nan)
    out = np.array(out)
    print(f"{name:24s} pass {np.mean(out > 0)*100:4.0f}%  median rho {np.nanmedian(out):+.2f}  per: {np.round(out, 1)}")
