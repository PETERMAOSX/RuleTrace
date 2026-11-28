"""Apply audited corrections to compiled items and expand them into per-count rule instances.

`layout` describes how document sections map to the routine (choreography-specific), e.g. for the study routine:
    {"1": {"pages": "1-7",  "front": 1,  "back": 5},
     "2": {"pages": "8-12", "front": 9,  "back": 13},
     "3": {"pages": "13-14","front": 17, "back": null},
     "4": {"pages": "15-18","front": 21, "back": 25}}
front/back = global index of the section's first unit for the front side and for its mirrored repeat.
"""
from __future__ import annotations

import copy
import re

from ..predicates import DEFAULT_TOL


def mirror_name(s):
    """Swap the side of a body-part name: L_arm <-> R_arm, waist_L <-> waist_R, L <-> R."""
    s = re.sub(r"^(L|R)(_|$)", lambda m: ("R" if m.group(1) == "L" else "L") + m.group(2), s)
    return re.sub(r"_(L|R)$", lambda m: "_" + ("R" if m.group(1) == "L" else "L"), s)


def mirror_pred(p):
    if "any_of" in p:
        return {"any_of": [[mirror_pred(q) for q in g] for g in p["any_of"]]}
    q = copy.deepcopy(p)
    q["args"] = [mirror_name(a) for a in q["args"]]
    return q


def mirror_text_zh(t):
    return t.translate(str.maketrans({"左": "右", "右": "左"}))


def fill_tol(p):
    if "any_of" in p:
        return {"any_of": [[fill_tol(q) for q in g] for g in p["any_of"]]}
    p = dict(p)
    if p.get("op") == "approx" and p.get("tol") is None:
        p["tol"] = DEFAULT_TOL.get(p["signal"], 0.1); p.setdefault("tol_source", "default")
    return p


def apply_corrections(items, corrections):
    """corrections: {item_index: {status, reason, predicates? | replace_pred? | mirror_of_item? | window_beats? | visual?}}"""
    items = copy.deepcopy(items); log = []
    order = sorted(range(len(items)), key=lambda i: ("mirror_of_item" in corrections.get(str(i), {}), i))
    for i in order:
        it = items[i]; c = corrections.get(str(i))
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
            src = [items[c["mirror_of_item"]]] + ([items[c["mirror_of_item_legs"]]] if "mirror_of_item_legs" in c else [])
            it["predicates"] = [mirror_pred(fill_tol(q)) for x in src for q in x["predicates"]]
        if "window_beats" in c:
            it["window_beats"] = c["window_beats"]
        if "visual" in c:
            it["visual"] = (it.get("visual") or "") + ("；" if it.get("visual") else "") + c["visual"]
        log.append(dict(idx=i, status=c["status"], error=c.get("error"), reason=c["reason"]))
    return items, log


def expand(items, layout, document="rules.pdf", per_unit=8, mirror_text=mirror_text_zh):
    inst = []
    for i, it in enumerate(items):
        sec = layout[str(it.get("section", it.get("combo")))]
        preds = [fill_tol(p) for p in it.get("predicates", [])]
        for side, g0, mirror in [("front", sec["front"], False), ("back", sec.get("back"), True)]:
            if g0 is None:
                continue
            for b in it["beats"]:
                g = g0 + it["eight"] - 1
                inst.append(dict(
                    rule_id=f"R{i:02d}{'m' if mirror else ''}", src_item=i, section=str(it.get("section", it.get("combo"))),
                    side=side, eight=g, beat=b, count=f"{g}-{b}", part=it.get("part", "whole"), temporal=it.get("temporal", "F"),
                    text=mirror_text(it["text"]) if mirror else it["text"],
                    predicates=[mirror_pred(p) for p in preds] if mirror else preds,
                    visual=mirror_text(it.get("visual", "")) if mirror else it.get("visual", ""),
                    source=dict(document=document, pages=sec.get("pages", ""), text=it["text"],
                                derived="mirror of front side" if mirror else "original"),
                    audit=it.get("audit", "unchanged"), window_beats=it.get("window_beats", [-0.5, 0.5])))
    return inst
