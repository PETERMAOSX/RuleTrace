"""The predicate library: the target language of rule compilation, plus validation and human-readable rendering."""
from __future__ import annotations

SIGNALS = {  # signal -> (number of args, unit)
    "elev": (1, "deg"), "joint": (1, "deg"), "between": (2, "deg"),
    "dist": (2, "torso"), "feet_sep": (0, "hip"), "shoulder_lift": (1, "torso"),
}
SEGMENTS = ["L_upperarm", "L_forearm", "L_arm", "R_upperarm", "R_forearm", "R_arm", "L_thigh", "L_shank", "R_thigh", "R_shank"]
JOINT_NAMES = ["L_elbow", "R_elbow", "L_knee", "R_knee"]
POINTS = ["L_wrist", "R_wrist", "nose", "head_back", "L_hip", "R_hip", "waist_L", "waist_R", "belly", "L_ankle", "R_ankle",
          "L_knee", "R_knee"]
OPS = ("approx", "ge", "le")
DEFAULT_TOL = {"elev": 15.0, "joint": 15.0, "between": 15.0}


def validate(p, path="") -> list[str]:
    """Return a list of problems with one predicate (recursing into any_of). Empty list = valid."""
    errs = []
    if "any_of" in p:
        if not isinstance(p["any_of"], list) or not p["any_of"]:
            return [f"{path}: any_of must be a non-empty list of groups"]
        for gi, g in enumerate(p["any_of"]):
            for qi, q in enumerate(g):
                errs += validate(q, f"{path}.any_of[{gi}][{qi}]")
        return errs
    s, args = p.get("signal"), p.get("args", [])
    if s not in SIGNALS:
        return [f"{path}: unknown signal {s!r}"]
    if len(args) != SIGNALS[s][0]:
        errs.append(f"{path}: {s} takes {SIGNALS[s][0]} args, got {len(args)}")
    allowed = {"elev": SEGMENTS, "between": SEGMENTS, "joint": JOINT_NAMES, "dist": POINTS, "shoulder_lift": ["L", "R"]}.get(s)
    if allowed is not None:
        errs += [f"{path}: {s} cannot take {a!r}" for a in args if a not in allowed]
    if p.get("op") not in OPS:
        errs.append(f"{path}: op must be one of {OPS}")
    if not isinstance(p.get("value"), (int, float)):
        errs.append(f"{path}: value must be a number")
    return errs


def validate_rules(instances) -> list[str]:
    errs = []
    for r in instances:
        for i, p in enumerate(r.get("predicates", [])):
            errs += validate(p, f"{r.get('rule_id')}@{r.get('count')}.predicates[{i}]")
        if r.get("temporal", "F") not in ("F", "G"):
            errs.append(f"{r.get('rule_id')}@{r.get('count')}: temporal must be F or G")
    return errs


# ------------------------------------------------------------------------------------------------ rendering
_ZH = {"L_upperarm": "左大臂", "L_forearm": "左小臂", "L_arm": "左臂(整臂)", "R_upperarm": "右大臂", "R_forearm": "右小臂",
       "R_arm": "右臂(整臂)", "L_thigh": "左大腿", "R_thigh": "右大腿", "L_shank": "左小腿", "R_shank": "右小腿",
       "L_elbow": "左肘", "R_elbow": "右肘", "L_knee": "左膝", "R_knee": "右膝", "L_wrist": "左腕", "R_wrist": "右腕",
       "waist_L": "左腰", "waist_R": "右腰", "head_back": "头后", "belly": "腹部", "L_hip": "左髋", "R_hip": "右髋",
       "L_ankle": "左踝", "R_ankle": "右踝", "nose": "鼻", "L": "左", "R": "右"}
_OP = {"approx": "≈", "ge": "≥", "le": "≤"}
UNIT_ZH = {"elev": "°", "joint": "°", "between": "°", "dist": "倍躯干长", "shoulder_lift": "倍躯干长", "feet_sep": "倍髋宽"}
UNIT_EN = {"elev": "°", "joint": "°", "between": "°", "dist": "× torso", "shoulder_lift": "× torso", "feet_sep": "× hip width"}


def fmt(p, original=True, lang="zh"):
    """Readable form of a predicate; `original=True` shows the document's value before exemplar calibration."""
    if "any_of" in p:
        sep_or, sep_and = (" 或 ", "且") if lang == "zh" else (" or ", " and ")
        return "(" + sep_or.join(sep_and.join(fmt(q, original, lang) for q in g) for g in p["any_of"]) + ")"
    a = [(_ZH.get(x, x) if lang == "zh" else x) for x in p["args"]]
    if lang == "zh":
        s = {"elev": f"{a[0] if a else ''}与水平面夹角", "joint": f"{a[0] if a else ''}内角", "between": f"{'/'.join(a)}夹角",
             "dist": f"{'-'.join(a)}距离", "shoulder_lift": f"{a[0] if a else ''}肩上提", "feet_sep": "两脚间距/髋宽"}[p["signal"]]
        unit = UNIT_ZH[p["signal"]]
    else:
        s = {"elev": f"elevation({a[0] if a else ''})", "joint": f"angle({a[0] if a else ''})", "between": f"angle({', '.join(a)})",
             "dist": f"dist({', '.join(a)})", "shoulder_lift": f"shoulder_lift({a[0] if a else ''})", "feet_sep": "feet_sep"}[p["signal"]]
        unit = UNIT_EN[p["signal"]]
    tol = f"±{p['tol']:g}" if p.get("op") == "approx" and p.get("tol") is not None else ""
    val = p.get("calibrated_from", p["value"]) if original else p["value"]
    return f"{s}{_OP[p['op']]}{val:g}{unit}{tol}"
