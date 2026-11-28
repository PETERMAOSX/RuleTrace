"""Run an existing rule evaluator unchanged, but record the per-frame signal values that every rule instance is computed
from, so that the full Differentiable Rule Scoring (smooth STL, learned tolerances, temporal sharpness, credit temperature,
monotone weights) can be trained on any dataset.
Usage: python drs_dump.py <out.json.gz> <evaluator.py> [evaluator args...]   (env as the evaluator needs)"""
import gzip, json, os, runpy, sys
import numpy as np
OUT, SCRIPT = sys.argv[1], sys.argv[2]
sys.argv = [SCRIPT] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(os.path.abspath(SCRIPT)))
import dive_eval as E
REC, VID = [], [-1]
_init = E.Sig.__init__
def init(self, *a, **k):
    VID[0] += 1; _init(self, *a, **k)
E.Sig.__init__ = init
_eval = E.evaluate_rule
def evaluate_rule(sg, rule, m):
    out = _eval(sg, rule, m)
    atoms = []
    for p in rule["predicates"]:
        x, ok = sg.get(p["signal"]); x, ok = np.asarray(x, float)[m], np.asarray(ok, bool)[m]
        ok = ok & ~np.isnan(x)
        atoms.append(dict(sig=p["signal"], op=p["op"], v=float(p["value"]), x=np.round(np.nan_to_num(x), 3).tolist(), ok=ok.astype(int).tolist()))
    REC.append(dict(vid=VID[0], rule_id=str(rule.get("rule_id")), temporal=rule.get("temporal", "F"), mask=int(np.flatnonzero(m)[0]) if m.any() else -1,
                    atoms=atoms, kind=E.SIGKIND))
    return out
E.evaluate_rule = evaluate_rule
for mod in list(sys.modules.values()):                     # evaluators that did `import dive_eval as E` share this module object
    pass
runpy.run_path(SCRIPT, run_name="__main__")
# instances: (vid, rule_id, window start) -> OR over consecutive alternatives
inst = {}
for r in REC:
    key = (r["vid"], r["rule_id"], r["mask"])
    d = inst.setdefault(key, dict(vid=r["vid"], rule_id=r["rule_id"], temporal=r["temporal"], groups=[]))
    d["groups"].append(r["atoms"])
json.dump(dict(script=SCRIPT, argv=sys.argv, n_videos=VID[0] + 1, instances=list(inst.values()),
               kind={k: v for k, v in E.SIGKIND.items()}, scale=E.SCALE), gzip.open(OUT, "wt"))
print("dumped", len(inst), "instances from", VID[0] + 1, "videos ->", OUT)
