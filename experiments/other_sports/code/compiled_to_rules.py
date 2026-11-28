"""Turn raw compiler output (compile_xds.py, unaudited) into the evaluators' rule format, using only the vocabulary of the
rule document itself (its phase names and the conditions it states); nothing is taken from the hand-audited rules.
Usage: python compiled_to_rules.py diving|aqa7 <compiled.json> <out.json>"""
import os
import json, sys
KIND, CF, OUT = sys.argv[1:4]; C = json.load(open(CF))["items"]
def preds(it):
    ps = it.get("predicates") or []; simple = [p for p in ps if isinstance(p, dict) and "signal" in p]
    anys = [p["any_of"] for p in ps if isinstance(p, dict) and "any_of" in p]
    return simple, (anys[0] if anys else None)
rules = []
if KIND == "diving":
    PH = {"起跳": "takeoff", "空中": "flight", "入水前": "pre_entry", "入水": "entry"}
    POS = {"屈体": "pike", "抱膝": "tuck", "直体": "straight"}
    for it in C:
        ph = it.get("phase", ""); base = ph.split("（")[0]; pos = next((v for k, v in POS.items() if k in ph), None)
        vis = (it.get("visual") or "") + ph
        when = f"pos={pos}" if pos else ("head_first" if "头先" in vis else ("feet_first" if "脚先" in vis else "always"))
        simple, anys = preds(it)
        r = dict(rule_id=it["rule_id"], phase="flight_pos" if pos else PH.get(base, "flight"), when=when, temporal=it.get("temporal", "F"),
                 part="visual" if any(p["signal"] == "splash" for p in simple) else "body", text=ph, predicates=simple)
        if anys: r["predicates_any"] = anys
        rules.append(r)
    json.dump(dict(dataset="diving (compiled, unaudited)", rules=rules), open(OUT, "w"), ensure_ascii=False, indent=1)
else:
    A = json.load(open(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/code/rules_aqa7_v1.json")))      # only the phase *definitions* (windows) are reused; rules are replaced
    PH = {"第一腾空": "first_flight", "推手": "support", "第二腾空": "second_flight", "落地": "landing", "腾空中段": "element_mid", "落网前": "element_end"}
    for sp in A["sports"].values(): sp["rules"] = []
    for it in C:
        sport = "gym_vault" if it["rule_id"].startswith("V") else "trampoline"
        simple, anys = preds(it)
        r = dict(rule_id=it["rule_id"], phase=PH.get(it.get("phase"), "element_mid"), temporal=it.get("temporal", "F"), part="body", predicates=simple)
        if anys: r["predicates_any"] = anys
        A["sports"][sport]["rules"].append(r)
    A["source"] = A.get("source", "") + " | rules: compiled, unaudited"
    json.dump(A, open(OUT, "w"), ensure_ascii=False, indent=1)
print(len(C), "items ->", OUT)
