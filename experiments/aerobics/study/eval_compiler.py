"""Auto-grade compiled rule sets (S4) against the audited front-side rule set.
Reference = qwen3.8 compilation + audited corrections (rules/corrections_v1.json), i.e. the frozen v1 front items.
Caveat: the reference was derived from qwen3.8's output, so unchanged qwen3.8 items match by construction;
equivalent-but-differently-written predicates of other models count as mismatches (strict lower bound)."""
import copy, difflib, json, sys
from common import ROOT
import s4_expand as X


def reference():
    items = json.loads((ROOT / "outputs/s4/qwen3.8/compiled_front.json").read_text())
    corr = json.loads((ROOT / "rules/corrections_v1.json").read_text())
    for i, it in sorted(enumerate(items), key=lambda z: ("mirror_of_item" in corr.get(str(z[0]), {}), z[0])):
        c = corr.get(str(i))
        if not c:
            continue
        if "predicates" in c:
            it["predicates"] = c["predicates"]
        if "replace_pred" in c:
            f, t = c["replace_pred"]["from"], c["replace_pred"]["to"]
            it["predicates"] = [t if (p.get("signal") == f["signal"] and p.get("args") == f["args"]) else p for p in it["predicates"]]
        if "mirror_of_item" in c:
            src = [items[c["mirror_of_item"]], items[c["mirror_of_item_legs"]]]
            it["predicates"] = [X.mirror_pred(q) for x in src for q in x["predicates"]]
    return items


def canon(p):
    if "any_of" in p:
        return ("any", frozenset(frozenset(canon(q) for q in g) for g in p["any_of"]))
    v = p.get("value")
    try:
        v = round(float(v) / 5) * 5 if p.get("signal") in ("elev", "joint", "between") else round(float(v), 2)
    except Exception:
        v = str(v)
    return (p.get("signal"), tuple(p.get("args") or []), p.get("op"), v)


def cset(it):
    return frozenset(canon(p) for p in it.get("predicates") or [] if isinstance(p, dict))


def match(ref, cand):
    used, pairs = set(), []
    for i, r in enumerate(ref):
        best, bj = 0, None
        for j, c in enumerate(cand):
            if j in used or c.get("combo") != r["combo"] or c.get("eight") != r["eight"]:
                continue
            rb, cb = set(r["beats"]), set(c.get("beats") or [])
            s = len(rb & cb) / max(1, len(rb | cb)) + difflib.SequenceMatcher(None, r["text"], str(c.get("text", ""))).ratio()
            if s > best:
                best, bj = s, j
        if bj is not None and best > 0.8:
            used.add(bj)
        else:
            bj = None
        pairs.append((i, bj))
    return pairs, len(cand) - len(used)


def grade(tag, ref):
    f = ROOT / "outputs/s4" / tag / "compiled_front.json"
    cand = json.loads(f.read_text())
    pairs, extra = match(ref, cand)
    exact = partial = miss = 0; rows = []
    for i, j in pairs:
        if j is None:
            miss += 1; rows.append((i, "missing")); continue
        a, b = cset(ref[i]), cset(cand[j])
        if a == b:
            exact += 1; rows.append((i, "exact"))
        else:
            jac = len(a & b) / max(1, len(a | b))
            partial += jac >= 0.5; rows.append((i, f"diff{jac:.2f}"))
    return dict(tag=tag, n_ref=len(ref), n_cand=len(cand), exact=exact, partial=partial, missing=miss, extra=extra, rows=rows)


if __name__ == "__main__":
    ref = reference()
    out = {}
    for tag in sys.argv[1:]:
        g = grade(tag, ref); out[tag] = g
        print(f"{tag:28s} n={g['n_cand']:3d} exact {g['exact']:2d}/{g['n_ref']} ({g['exact']/g['n_ref']:.0%})  jac>=.5 {g['partial']:2d}  missing {g['missing']:2d}  extra {g['extra']:2d}")
    (ROOT / "outputs/eval_compiler.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
