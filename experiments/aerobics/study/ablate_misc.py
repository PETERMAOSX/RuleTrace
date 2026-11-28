"""Cheap ablations on the rule component (no MLLM): default tolerance sweep. (2D run is driven by AQA_NODEPTH.)"""
import json, copy, subprocess, sys
from common import ROOT

def set_tol(preds, tol):
    out = []
    for p in preds:
        if "any_of" in p:
            out.append({"any_of": [set_tol(g, tol) for g in p["any_of"]]}); continue
        q = dict(p)
        if q.get("op") == "approx" and q.get("tol_source") == "default" and q["signal"] in ("elev", "joint", "between"):
            q["tol"] = tol
        out.append(q)
    return out

R = json.loads((ROOT / "rules/rules_v1.json").read_text())
for tol in (10, 15, 20, 25):
    X = copy.deepcopy(R)
    for x in X["instances"]:
        x["predicates"] = set_tol(x["predicates"], tol)
    (ROOT / f"rules/_abl_tol{tol}.json").write_text(json.dumps(X, ensure_ascii=False))
print("ok")
