"""Pre-specified (not fitted) aggregation of verdicts into component scores, and form similarity to the exemplar."""
from __future__ import annotations

import numpy as np

from .grounding import cost, descriptors


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def form_vs_exemplar(sig, counts, ex_sig, ex_counts, period):
    """Per-count (1 - cos) cost of the performer against the demonstration, count by count. Returns (score, costs)."""
    Ef, Em = descriptors(ex_sig, np.array([c["start"] for c in ex_counts]), period)
    F, m = descriptors(sig, np.array([c["start"] for c in counts]), period)
    c, _ = cost(F, m, Ef, Em)
    ok = np.array([cc["status"] != "out_of_video" for cc in counts])
    c = np.where(ok, c, np.nan)
    return (float(100 * (1 - np.nanmean(c))) if np.isfinite(c).any() else float("nan")), c


def final_verdicts(rules, stl, visual: dict | None = None):
    """Merge pose verdicts with (optional) MLLM visual verdicts for visual-only requirements."""
    visual = visual or {}
    out = {}
    for r, e in zip(rules, stl):
        v = e["verdict"]
        if v == "visual":
            vv = visual.get((r["rule_id"], r["count"]), {}).get("verdict")
            v = vv if vv in ("T", "F", "?") else "visual"
        out[(r["rule_id"], r["count"])] = v
    return out


def component_scores(stl, final, counts, form, period, n_rules, weights=None, temperature=0.5):
    """S_rule = mean sigma(rho/temperature) (visual checks 1/0); S_rhythm = share of counts within T/4 of the beat."""
    weights = weights or dict(rule=0.5, rhythm=0.25, form=0.25)
    us = []
    for e in stl:
        v = final.get((e["rule_id"], e["count"]), e["verdict"])
        if e["verdict"] in ("T", "F") and e.get("rho") is not None:
            us.append(float(sigmoid(e["rho"] / temperature)))
        elif v in ("T", "F"):
            us.append(1.0 if v == "T" else 0.0)
    inv = [c for c in counts if c["status"] != "out_of_video"]
    sc = dict(rule=100 * float(np.mean(us)) if us else 0.0,
              rhythm=100 * float(np.mean([abs(c["delta"]) <= period / 4 for c in inv])) if inv else 0.0,
              form=form, coverage=len(us) / max(1, n_rules))
    sc["total"] = sum(weights[k] * (sc[k] if np.isfinite(sc[k]) else 0.0) for k in weights)
    return sc
