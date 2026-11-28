import json
SEG = {"L_upperarm": "左大臂", "L_forearm": "左小臂", "L_arm": "左臂(整臂)", "R_upperarm": "右大臂", "R_forearm": "右小臂",
       "R_arm": "右臂(整臂)", "L_thigh": "左大腿", "R_thigh": "右大腿", "L_shank": "左小腿", "R_shank": "右小腿",
       "L_elbow": "左肘", "R_elbow": "右肘", "L_knee": "左膝", "R_knee": "右膝", "L_wrist": "左腕", "R_wrist": "右腕",
       "waist_L": "左腰", "waist_R": "右腰", "head_back": "头后", "belly": "腹部", "L_hip": "左髋", "R_hip": "右髋",
       "L_ankle": "左踝", "R_ankle": "右踝", "nose": "鼻", "L_knee_": "", "L": "左", "R": "右"}
OP = {"approx": "≈", "ge": "≥", "le": "≤"}
def fmt(p):
    if "any_of" in p:
        return "（" + " 或 ".join("且".join(fmt(q) for q in g) for g in p["any_of"]) + "）"
    a = [SEG.get(x, x) for x in p["args"]]
    s = {"elev": f"{a[0] if a else ''}与水平面夹角", "joint": f"{a[0] if a else ''}内角", "between": f"{'/'.join(a)}夹角",
         "dist": f"{'-'.join(a)}距离", "shoulder_lift": f"{a[0] if a else ''}肩上提", "feet_sep": "两脚间距/髋宽"}[p["signal"]]
    tol = f"±{p['tol']:g}" if p.get("op") == "approx" and p.get("tol") is not None else ""
    unit = "°" if p["signal"] in ("elev", "joint", "between") else ""
    return f"{s}{OP[p['op']]}{p['value']:g}{unit}{tol}"
D = json.load(open("rules/rules_v1_draft.json"))
items = {}
for x in D["instances"]:
    if x["side"] != "front":
        continue
    items.setdefault(x["src_item"], x)
corr = {str(c["idx"]): c for c in D["corrections"]}
FLAG = {"fixed": "🛠 已修正", "confirm": "❓ 请确认", "ok_note": "📝 有注释", "unchanged": "✅"}
L = ["# 规则审校表 v1（qwen3.8 编译 + Claude 审校）", "",
     "请对照 `完整动作标准.pdf` 逐条检查。**重点看标 ❓ 的 3 条**。反面（镜像）规则由程序自动生成，不需要单独检查。",
     "未注明容差的角度一律按 ±15°（研究者设定），之后可以统一调整。", "",
     "| # | 组合-八拍 | 拍 | 原文 | 编译结果（可测部分） | 需看图判断 | 状态 | 审校说明 |", "|---|---|---|---|---|---|---|---|"]
for i in sorted(items):
    x = items[i]; c = corr.get(str(i))
    comb_e = f"{x['combo']}-{x['eight'] - {1:0,2:8,3:16,4:20}[x['combo']]}"
    beats = sorted({y['beat'] for y in D['instances'] if y['src_item'] == i and y['side'] == 'front'})
    L.append(f"| {i} | {comb_e} | {','.join(map(str, beats))} | {x['source']['text'].strip()[:60]} | {'；'.join(fmt(p) for p in x['predicates']) or '—'} | "
             f"{x['visual'] or ''} | {FLAG[x['audit']]} | {(c or {}).get('reason', '')} |")
open("rules/REVIEW_v1.md", "w").write("\n".join(L))
print(len(items), "rows")
