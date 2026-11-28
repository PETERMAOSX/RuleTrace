"""Dump, for every unique routine, the raw per-frame atom signals of every measurable rule instance inside its count
window, plus timing lags and per-count form costs. This is the input of the differentiable rule-to-score learner.
Output: learn/atoms.pkl"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study"))
from common import grade  # noqa: E402
import json, pickle
from pathlib import Path
import numpy as np
import pipeline as P
from common import ROOT, DUPS
import s5_stl as S5

import os; OUT = Path(os.environ.get("DRS_OUT", str(Path(__file__).resolve().parent / "learn"))); OUT.mkdir(exist_ok=True)
I = json.loads((ROOT / "outputs/s2_interval.json").read_text())
R = json.loads((ROOT / os.environ.get("DRS_RULES", "rules/rules_v1_cal.json")).read_text())["instances"]
SIGS = list(S5.SCALE)


def atom_raw(sg, p, m):
    x, ok = sg.signal(p["signal"], p["args"])
    return dict(sig=SIGS.index(p["signal"]), op=p["op"], v=float(p["value"]), tol=float(p.get("tol") or 0.0),
                x=np.asarray(x[m], np.float32), ok=np.asarray(ok[m], bool))


def tree(sg, preds, m):
    """conjunction of nodes; node = ('atom', dict) | ('or', [conjunction, ...])"""
    out = []
    for p in preds:
        if "any_of" in p:
            out.append(("or", [tree(sg, g, m) for g in p["any_of"]]))
        else:
            out.append(("atom", atom_raw(sg, p, m)))
    return out


data = {}
for v, info in sorted(I["videos"].items()):
    if v in DUPS:
        continue
    npz = ROOT / f"outputs/s2_pose/{v}.npz"
    off = info["routine_start"] - I["routine_start_ref"]
    A, sig = P.align(npz, off, info["duration"])
    sg = S5.Signals(sig, np.load(npz)["k2d"].astype(float))
    ev = S5.evaluate(sg, R, A["counts"])
    win = {c["count"]: c for c in A["counts"]}
    inst = []
    for r, e in zip(R, ev):
        if e["verdict"] not in ("T", "F") or not r["predicates"]:
            continue                                   # gated / unobservable / visual-only: excluded as in the evaluator
        c = win[r["count"]]; T = c["end"] - c["start"]
        st, en = c["beat_time"] - 0.5 * T, c["beat_time"] + 0.5 * T
        m = (sg.t >= st) & (sg.t < en)
        S5.Signals.signal  # noqa
        inst.append(dict(rule=r["rule_id"], count=r["count"], part=r["part"], combo=r["combo"], temporal=r["temporal"],
                         tree=tree(sg, r["predicates"], m), rho=e["rho"]))
    form, fc = P.form_vs_exemplar(sig, A["counts"], A["T"]) if v != P.EX else (100.0, np.zeros(len(A["counts"])))
    data[v] = dict(teacher=grade(v), T=A["T"], inst=inst,
                   delta=np.array([c["delta"] for c in A["counts"] if c["status"] != "out_of_video"], np.float32),
                   form_cost=np.array([x for x in fc if not np.isnan(x)], np.float32), n_rules=len(R))
    print(v, len(inst), flush=True)
pickle.dump(dict(signals=SIGS, scale=[S5.SCALE[s] for s in SIGS], videos=data), open(OUT / "atoms.pkl", "wb"))
