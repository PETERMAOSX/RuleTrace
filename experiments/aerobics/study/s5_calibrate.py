"""Exemplar-anchored threshold calibration.

The rule document's own demonstration video (R05: every PDF screenshot was taken from it)
is treated as the normative execution. For each atom of each count-specific rule instance, if the
exemplar fails it, the threshold is moved toward the exemplar's measured value, by at most CAP.
No student/teacher scores are used. The exemplar (and its byte-identical duplicate) are then
excluded from evaluation.
"""
import copy, json
import numpy as np
from common import ROOT
from posefeat import load_signals
from s5_stl import Signals, atom_rho, formula_rho

EXEMPLAR = "R05"
CAP = {"elev": 20.0, "joint": 20.0, "between": 20.0, "dist": 0.3, "feet_sep": 0.5, "shoulder_lift": 0.05}
MARGIN = {"elev": 3.0, "joint": 3.0, "between": 3.0, "dist": 0.03, "feet_sep": 0.05, "shoulder_lift": 0.005}


def cal_atom(sg, p, m, log, rid):
    r, ok, x = atom_rho(sg, p, m)
    import s5_stl as _S
    if _S.ATOM_F:  # per-atom semantics: calibrate each atom at its own best frame (same as default) -> unchanged
        pass
    if not ok.any():
        return p
    k = int(np.nanargmax(np.where(ok, r, -np.inf)))
    if r[k] > 0:
        return p
    xe, s = float(x[k]), p["signal"]
    q = dict(p)
    if p["op"] == "approx":
        shift = float(np.clip(xe - p["value"], -CAP[s], CAP[s]))
        q["value"] = round(p["value"] + shift, 2)
    elif p["op"] == "ge":
        q["value"] = round(p["value"] - min(CAP[s], p["value"] - xe + MARGIN[s]), 3)
    elif p["op"] == "le":
        q["value"] = round(p["value"] + min(CAP[s], xe - p["value"] + MARGIN[s]), 3)
    q["calibrated_from"] = p["value"]
    log.append(dict(rule=rid, signal=s, args=p["args"], op=p["op"], old=p["value"], new=q["value"], exemplar=round(xe, 2)))
    return q


def cal_preds(sg, preds, m, log, rid):
    out = []
    for p in preds:
        if "any_of" in p:
            scores = []
            for g in p["any_of"]:
                rr, _ = formula_rho(sg, g, m)
                scores.append(np.nanmax(rr) if (~np.isnan(rr)).any() else -np.inf)
            b = int(np.argmax(scores))
            groups = [cal_preds(sg, g, m, log, rid) if i == b else g for i, g in enumerate(p["any_of"])]
            out.append({"any_of": groups})
        else:
            out.append(cal_atom(sg, p, m, log, rid))
    return out


def main(src="rules/rules_v1.json", dst="rules/rules_v1_cal.json"):
    R = json.loads((ROOT / src).read_text())
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())["videos"][EXEMPLAR]["counts"]
    cs = {c["count"]: c for c in A}
    sg = Signals(load_signals(ROOT / f"outputs/s2_pose/{EXEMPLAR}.npz"), np.load(ROOT / f"outputs/s2_pose/{EXEMPLAR}.npz")["k2d"].astype(float))
    log, n_skip = [], 0
    out = copy.deepcopy(R)
    for x in out["instances"]:
        c = cs[x["count"]]
        if c["status"] == "out_of_video" or not x["predicates"]:
            n_skip += 1; continue
        T = c["end"] - c["start"]; w0, w1 = x.get("window_beats", [-0.5, 0.5])
        m = (sg.t >= c["beat_time"] + w0 * T) & (sg.t < c["beat_time"] + w1 * T)
        x["predicates"] = cal_preds(sg, x["predicates"], m, log, x["rule_id"] + "@" + x["count"])
    out["version"] = "v1-cal"; out["calibration"] = dict(exemplar=EXEMPLAR, cap=CAP, n_adjusted_atoms=len(log),
                                                         n_skipped_instances=n_skip, log=log)
    (ROOT / dst).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    capped = sum(1 for l in log if abs(l["new"] - l["old"]) >= CAP[l["signal"]] - 1e-6)
    print(f"adjusted {len(log)} atoms; {capped} hit the cap; skipped {n_skip} instances")
    by = {}
    for l in log:
        by.setdefault(l["signal"], []).append(l["new"] - l["old"])
    for s, d in by.items():
        print(f"  {s:13s} n={len(d):3d} median shift {np.median(d):+.2f}")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
