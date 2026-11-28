"""Exemplar-anchored threshold calibration.

The document's own demonstration recording is treated as the normative execution: for each atom of each rule
instance the exemplar fails, the threshold moves toward the exemplar's measured value by at most CAP.
No learner scores are used.
"""
from __future__ import annotations

import copy

import numpy as np

from ..stl import atom_rho, formula_rho, window_mask

CAP = {"elev": 20.0, "joint": 20.0, "between": 20.0, "dist": 0.3, "feet_sep": 0.5, "shoulder_lift": 0.05}
MARGIN = {"elev": 3.0, "joint": 3.0, "between": 3.0, "dist": 0.03, "feet_sep": 0.05, "shoulder_lift": 0.005}


def _cal_atom(sg, p, m, log, rid):
    r, ok, x = atom_rho(sg, p, m)
    if not ok.any():
        return p
    k = int(np.nanargmax(np.where(ok, r, -np.inf)))
    if r[k] > 0:
        return p
    xe, s = float(x[k]), p["signal"]
    q = dict(p)
    if p["op"] == "approx":
        q["value"] = round(p["value"] + float(np.clip(xe - p["value"], -CAP[s], CAP[s])), 2)
    elif p["op"] == "ge":
        q["value"] = round(p["value"] - min(CAP[s], p["value"] - xe + MARGIN[s]), 3)
    elif p["op"] == "le":
        q["value"] = round(p["value"] + min(CAP[s], xe - p["value"] + MARGIN[s]), 3)
    q["calibrated_from"] = p["value"]
    log.append(dict(rule=rid, signal=s, args=p["args"], op=p["op"], old=p["value"], new=q["value"], exemplar=round(xe, 2)))
    return q


def _cal_preds(sg, preds, m, log, rid):
    out = []
    for p in preds:
        if "any_of" in p:
            scores = []
            for g in p["any_of"]:
                rr, _ = formula_rho(sg, g, m)
                scores.append(np.nanmax(rr) if (~np.isnan(rr)).any() else -np.inf)
            b = int(np.argmax(scores))
            out.append({"any_of": [_cal_preds(sg, g, m, log, rid) if i == b else g for i, g in enumerate(p["any_of"])]})
        else:
            out.append(_cal_atom(sg, p, m, log, rid))
    return out


def calibrate(instances, exemplar_signals, exemplar_counts):
    """Returns (calibrated instances, log)."""
    cs = {c["count"]: c for c in exemplar_counts}
    out, log = copy.deepcopy(instances), []
    for x in out:
        c = cs[x["count"]]
        if c["status"] == "out_of_video" or not x["predicates"]:
            continue
        x["predicates"] = _cal_preds(exemplar_signals, x["predicates"], window_mask(exemplar_signals, x, c), log,
                                     x["rule_id"] + "@" + x["count"])
    return out, log
