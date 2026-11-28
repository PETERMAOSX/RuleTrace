"""Schema validator for compiled rules: drops predicates outside the predicate library (unknown signal/argument/op,
non-numeric value). An item left without predicates becomes visual-only. Used for unaudited (raw) compiler outputs."""
import json, sys
from common import ROOT
from s5_stl import SEGS, JOINTS, SCALE
PTS = {"L_wrist", "R_wrist", "L_hip", "R_hip", "L_ankle", "R_ankle", "L_knee", "R_knee", "nose", "head_back", "waist_L", "waist_R", "belly"}


def ok(p):
    if not isinstance(p, dict):
        return False
    if "any_of" in p:
        return isinstance(p["any_of"], list) and len(p["any_of"]) > 0
    s, a, o = p.get("signal"), p.get("args") or [], p.get("op")
    try:
        float(p.get("value"))
    except Exception:
        return False
    if s not in SCALE or o not in ("approx", "ge", "le"):
        return False
    if o == "approx" and not isinstance(p.get("tol"), (int, float)):
        return False
    return {"elev": lambda: len(a) >= 1 and a[0] in SEGS, "joint": lambda: len(a) >= 1 and a[0] in JOINTS,
            "between": lambda: len(a) >= 2 and a[0] in SEGS and a[1] in SEGS,
            "dist": lambda: len(a) >= 2 and a[0] in PTS and a[1] in PTS,
            "feet_sep": lambda: True, "shoulder_lift": lambda: len(a) >= 1 and a[0] in ("L", "R")}[s]()


def clean(preds, stat):
    out = []
    for p in preds or []:
        if isinstance(p, dict) and "any_of" in p and isinstance(p["any_of"], list):
            gs = [g2 for g2 in (clean(g, stat) for g in p["any_of"] if isinstance(g, list)) if g2]
            if gs:
                out.append({"any_of": gs})
            else:
                stat["drop"] += 1
        elif ok(p):
            q = dict(p); q["value"] = float(q["value"]); q["args"] = list(q.get("args") or []); out.append(q)
        else:
            stat["drop"] += 1
        stat["n"] += 1
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    R = json.loads((ROOT / src).read_text()); stat = {"n": 0, "drop": 0}
    for x in R["instances"]:
        x["predicates"] = clean(x["predicates"], stat)
    (ROOT / dst).write_text(json.dumps(R, ensure_ascii=False))
    print("validated", src, "dropped", stat.get("drop"), "of", stat.get("n"), "predicates")
