"""Human-readable (Chinese) rendering of predicates."""
SEG = {"L_upperarm": "左大臂", "L_forearm": "左小臂", "L_arm": "左臂(整臂)", "R_upperarm": "右大臂", "R_forearm": "右小臂",
       "R_arm": "右臂(整臂)", "L_thigh": "左大腿", "R_thigh": "右大腿", "L_shank": "左小腿", "R_shank": "右小腿",
       "L_elbow": "左肘", "R_elbow": "右肘", "L_knee": "左膝", "R_knee": "右膝", "L_wrist": "左腕", "R_wrist": "右腕",
       "waist_L": "左腰", "waist_R": "右腰", "head_back": "头后", "belly": "腹部", "L_hip": "左髋", "R_hip": "右髋",
       "L_ankle": "左踝", "R_ankle": "右踝", "nose": "鼻", "L_knee_": "", "L": "左", "R": "右"}
OP = {"approx": "≈", "ge": "≥", "le": "≤"}
def fmt(p, original=True):
    if "any_of" in p:
        return "（" + " 或 ".join("且".join(fmt(q, original) for q in g) for g in p["any_of"]) + "）"
    a = [SEG.get(x, x) for x in p["args"]]
    s = {"elev": f"{a[0] if a else ''}与水平面夹角", "joint": f"{a[0] if a else ''}内角", "between": f"{'/'.join(a)}夹角",
         "dist": f"{'-'.join(a)}距离", "shoulder_lift": f"{a[0] if a else ''}肩上提", "feet_sep": "两脚间距/髋宽"}[p["signal"]]
    tol = f"±{p['tol']:g}" if p.get("op") == "approx" and p.get("tol") is not None else ""
    unit = {"elev": "°", "joint": "°", "between": "°", "dist": "倍躯干长", "shoulder_lift": "倍躯干长", "feet_sep": "倍髋宽"}[p["signal"]]
    val = p.get("calibrated_from", p["value"]) if original else p["value"]
    return f"{s}{OP[p['op']]}{val:g}{unit}{tol}"
