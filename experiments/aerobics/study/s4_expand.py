"""S4b: apply audited corrections, expand to per-count rule instances over 28 global eight-counts.

combo1: front G1-4, back(mirror) G5-8 ; combo2: front G9-12, back G13-16 ;
combo3: G17-20 (no back) ; combo4: front G21-24, back G25-28.
"""
import copy, json, re
from common import ROOT

BASE = {1: (1, 5), 2: (9, 13), 3: (17, None), 4: (21, 25)}
DEFAULT_TOL = {"elev": 15.0, "joint": 15.0, "between": 15.0}
PAGES = {1: "1-7", 2: "8-12", 3: "13-14", 4: "15-18"}


def mirror_name(s):
    # rules v1.1: also mirror suffix sides (waist_L <-> waist_R)
    s = re.sub(r"^(L|R)(_|$)", lambda m: ("R" if m.group(1) == "L" else "L") + m.group(2), s)
    return re.sub(r"_(L|R)$", lambda m: "_" + ("R" if m.group(1) == "L" else "L"), s)


def mirror_pred(p):
    if "any_of" in p:
        return {"any_of": [[mirror_pred(q) for q in g] for g in p["any_of"]]}
    q = copy.deepcopy(p)
    q["args"] = [mirror_name(a) for a in q.get("args") or [] if isinstance(a, str)]
    # rules v1.1: shoulder_lift sides are already swapped by mirror_name (v1 swapped them twice)
    return q


def mirror_text(t):
    return t.translate(str.maketrans({"左": "右", "右": "左"}))


def fill_tol(p):
    if "any_of" in p:
        return {"any_of": [[fill_tol(q) for q in g] for g in p["any_of"]]}
    p = dict(p)
    if p.get("op") == "approx" and p.get("tol") is None:
        p["tol"] = DEFAULT_TOL.get(p["signal"], 0.1); p.setdefault("tol_source", "default")
    return p


def main(src="outputs/s4/qwen3.8/compiled_front.json", out_name="rules_v1.json", version="v1", corr_path="rules/corrections_v1.json"):
    items = json.loads((ROOT / src).read_text())
    corr = {} if corr_path == "none" else json.loads((ROOT / corr_path).read_text())
    log = []
    for i, it in sorted(enumerate(items), key=lambda z: ("mirror_of_item" in corr.get(str(z[0]), {}), z[0])):
        c = corr.get(str(i))
        it["audit"] = "unchanged"
        if not c:
            continue
        it["audit"] = c["status"]; it["audit_reason"] = c["reason"]
        if "predicates" in c:
            it["predicates"] = c["predicates"]
        if "replace_pred" in c:
            f, t = c["replace_pred"]["from"], c["replace_pred"]["to"]
            it["predicates"] = [t if (p.get("signal") == f["signal"] and p.get("args") == f["args"]) else p for p in it["predicates"]]
        if "mirror_of_item" in c:
            src = [items[c["mirror_of_item"]], items[c["mirror_of_item_legs"]]]
            it["predicates"] = [mirror_pred(fill_tol(q)) for x in src for q in x["predicates"]]
        if "window_beats" in c:
            it["window_beats"] = c["window_beats"]
        if "visual" in c:
            it["visual"] = (it.get("visual") or "") + ("；" if it.get("visual") else "") + c["visual"]
        log.append(dict(idx=i, status=c["status"], error=c.get("error"), reason=c["reason"]))
    inst = []
    for i, it in enumerate(items):
        front, back = BASE[it["combo"]]
        preds = [fill_tol(p) for p in it.get("predicates", [])]
        for side, g0, mirror in [("front", front, False), ("back", back, True)]:
            if g0 is None:
                continue
            for b in it["beats"]:
                g = g0 + it["eight"] - 1
                inst.append(dict(
                    rule_id=f"R{i:02d}{'m' if mirror else ''}", src_item=i, combo=it["combo"], side=side,
                    eight=g, beat=b, count=f"{g}-{b}", part=it["part"], temporal=it.get("temporal", "F"),
                    text=mirror_text(it["text"]) if mirror else it["text"],
                    predicates=[mirror_pred(p) for p in preds] if mirror else preds,
                    visual=mirror_text(it.get("visual", "")) if mirror else it.get("visual", ""),
                    source=dict(pdf="完整动作标准.pdf", pages=PAGES[it["combo"]], text=it["text"],
                                derived="mirror of front side" if mirror else "original"),
                    audit=it["audit"], window_beats=it.get("window_beats", [-0.5, 0.5])))
    out = ROOT / "rules" / out_name
    out.write_text(json.dumps(dict(version=version, frozen="2026-10-30", n_items=len(items), n_instances=len(inst),
                                   corrections=log, instances=inst), ensure_ascii=False, indent=1))
    by = {}
    for x in log:
        by[x["status"]] = by.get(x["status"], 0) + 1
    covered = sorted({x["count"] for x in inst}, key=lambda s: tuple(map(int, s.split("-"))))
    print(f"items {len(items)} -> instances {len(inst)} over {len(covered)} distinct counts (of 224)")
    print("audit:", by, "| errors:", {e: sum(1 for x in log if x.get('error') == e) for e in {x.get('error') for x in log} if e})
    print("visual-only instances:", sum(1 for x in inst if not x["predicates"]))


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
