"""For each rule: pass rate on perfect videos, and measured values (perfect vs all) to separate miscompilation from bias."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study"))
from common import grade  # noqa: E402
import json, numpy as np
R = {x["rule_id"] + "@" + x["count"]: x for x in json.load(open("rules/rules_v1_draft.json"))["instances"]}
S = json.load(open("outputs/s5a_stl.json"))
perfect = [v for v in S if grade(v) == 100]
agg = {}
for v, ev in S.items():
    for e in ev:
        if e["verdict"] not in ("T", "F"): continue
        k = e["rule_id"]
        d = agg.setdefault(k, dict(p=[], a=[], mp=[], ma=[]))
        (d["p"] if v in perfect else d["a"]).append(e["verdict"] == "T")
        (d["mp"] if v in perfect else d["ma"]).append(e["measured"])
first = {}
for key, x in R.items():
    first.setdefault(x["rule_id"], x)
rows = sorted(agg.items(), key=lambda kv: np.mean(kv[1]["p"]) if kv[1]["p"] else 1)
for k, d in rows:
    pp = np.mean(d["p"]) if d["p"] else float("nan"); pa = np.mean(d["a"])
    if pp >= 0.5: continue
    x = first[k]
    def med(ms, i):
        vals = [m[i] for m in ms if m and i < len(m) and m[i] is not None]
        return np.median(vals) if vals else None
    preds = x["predicates"]
    desc = []
    for i, p in enumerate(preds):
        if "any_of" in p:
            desc.append("any_of(...)"); continue
        mp, ma = med(d["mp"], i), med(d["ma"], i)
        desc.append(f"{p['signal']}({','.join(p['args'])}){p['op']}{p['value']}: perfect~{mp} all~{ma}")
    print(f"{k:5s} perfect {pp*100:3.0f}% others {pa*100:3.0f}% | {x['text'][:28]}")
    for s in desc: print("        ", s)
