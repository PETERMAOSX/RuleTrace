"""Raw per-frame atom signals of every measurable rule instance (the input of DRS training and inference)."""
from __future__ import annotations

import numpy as np

from ..stl import SIGNAL_ORDER


def _atom_raw(sg, p, m):
    x, ok = sg.signal(p["signal"], p["args"])
    return dict(sig=SIGNAL_ORDER.index(p["signal"]), op=p["op"], v=float(p["value"]), tol=float(p.get("tol") or 0.0),
                x=np.asarray(x[m], np.float32), ok=np.asarray(ok[m], bool))


def _tree(sg, preds, m):
    """conjunction of nodes; node = ('atom', dict) | ('or', [conjunction, ...])"""
    return [("or", [_tree(sg, g, m) for g in p["any_of"]]) if "any_of" in p else ("atom", _atom_raw(sg, p, m)) for p in preds]


def routine_atoms(sg, rules, stl, counts):
    """Instances the evaluator could judge (T/F with predicates), each as a predicate tree over its count window."""
    win = {c["count"]: c for c in counts}
    out = []
    for r, e in zip(rules, stl):
        if e["verdict"] not in ("T", "F") or not r["predicates"]:
            continue
        c = win[r["count"]]; T = c["end"] - c["start"]
        m = (sg.t >= c["beat_time"] - 0.5 * T) & (sg.t < c["beat_time"] + 0.5 * T)
        out.append(dict(rule=r["rule_id"], count=r["count"], part=r.get("part", "whole"), temporal=r.get("temporal", "F"),
                        tree=_tree(sg, r["predicates"], m), rho=e.get("rho")))
    return out


def routine_record(sg, rules, stl, counts, form_cost, period, score=None):
    """One training/inference record."""
    return dict(teacher=score, T=period, inst=routine_atoms(sg, rules, stl, counts),
                delta=np.array([c["delta"] for c in counts if c["status"] != "out_of_video"], np.float32),
                form_cost=np.array([x for x in form_cost if x is not None and not np.isnan(x)], np.float32))
