"""E1 automatic verification of compiled rules (no human audit, no labels except C3's top-rated training performances).
C1 consistency: share of the 10 independent compiles (2 models x 5 seeds, T=0.7) that reproduce the reference rule exactly.
C2 schema/grounding: every signal is in the predicate library; every threshold appears in the rule document (or is a
   geometric constant 0/+-90/180, or a library default).
C3 exemplar (diving): the rule should hold on most top-rated training dives (top 10% judges' mean, decided instances).
Flags are compared with the edits a human audit made (reference != audited)."""
import json, glob, re, subprocess, difflib, sys, os, collections
import numpy as np
X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds"); V2 = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_v2")
C1_MIN = 0.5; C3_MIN = 0.5
num = lambda t: {round(float(x), 3) for x in re.findall(r"-?\d+(?:\.\d+)?", t)}
CONST = {0.0, 90.0, -90.0, 180.0}
LIBX = open(f"{X}/code/e1/signal_library_xds.md").read()
SIGX = set(re.findall(r"\b([a-zA-Z]+(?:_[a-zA-Z0-9]+)+|splash|tilt)\b", LIBX)) | {"elbow_max", "hands_sep", "wrist_to_hip", "elbow_to_ground_gap", "head_tilt", "feet_sep"}
NUMX = num(LIBX) | num(open(f"{X}/code/e1/compile_xds.py").read())
pdf = lambda p: subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True, text=True).stdout

def canon_p(p):
    if "any_of" in p: return ("OR",) + tuple(sorted(tuple(sorted(canon_p(q) for q in g)) for g in p["any_of"]))
    try: v = round(float(p.get("value")), 3)
    except Exception: v = None
    return (p.get("signal"), tuple(p.get("args") or []), p.get("op"), v, p.get("tol"))
def canon_item(it): return (it.get("temporal"), tuple(sorted(canon_p(p) for p in it.get("predicates", []))))
def canon_got(g, temporal): return (temporal, tuple(sorted(tuple(sorted((s, o, round(float(v), 3)) for s, o, v in grp)) for grp in g)))
def preds_flat(it):
    out = []
    for p in it.get("predicates", []):
        if "any_of" in p: [out.extend(g) for g in p["any_of"]]
        else: out.append(p)
    return out

def close(a, b):
    if type(a) != type(b): return False
    if isinstance(a, tuple):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= (15 if abs(a) >= 5 else max(0.1, 0.25 * abs(a)))
    return a == b


def evaluate(name, ref, runs, edited, doc_nums, sigset, c3=None, extra_nums=frozenset()):
    """ref: {rid: (canon, item)}; runs: list of {rid: canon}; edited: set of rid"""
    rows = []
    for rid, (cn, it) in ref.items():
        agree = np.mean([r.get(rid) == cn for r in runs]) if runs else float("nan")
        sagree = np.mean([r.get(rid) is not None and close(r.get(rid), cn) for r in runs]) if runs else float("nan")
        f1 = sagree < C1_MIN
        bad = []
        for p in preds_flat(it):
            if p.get("signal") not in sigset: bad.append("signal:%s" % p.get("signal"))
            try: v = round(float(p.get("value")), 3)
            except Exception: bad.append("value"); continue
            if v not in doc_nums and v not in CONST and v not in extra_nums and -v not in doc_nums and round(v * 100, 3) not in doc_nums: bad.append("value:%g" % v)
        f2 = bool(bad); f3 = c3 is not None and rid in c3 and c3[rid] < C3_MIN
        rows.append(dict(rid=rid, agree=round(float(agree), 2), sagree=round(float(sagree), 2), c1=f1, c2=f2, c2_why=bad, c3=bool(f3), c3_pass=c3.get(rid) if c3 else None, edited=rid in edited))
    n = len(rows); E = sum(r["edited"] for r in rows); fl = [r for r in rows if r["c1"] or r["c2"] or r["c3"]]
    tp = int(sum(r["edited"] for r in fl))
    summ = dict(dataset=name, n_rules=n, n_runs=len(runs), edited=E, flagged=len(fl), tp=tp,
                recall=round(tp / E, 2) if E else None, precision=round(tp / len(fl), 2) if fl else None,
                by_check={c: int(sum(r[c] for r in rows)) for c in ("c1", "c2", "c3")}, mean_agree=round(float(np.nanmean([r["agree"] for r in rows])), 2), mean_sagree=round(float(np.nanmean([r["sagree"] for r in rows])), 2))
    return summ, rows

OUT = {}
# ---------------- cross-dataset documents compiled by compile_xds.py
DOCS = dict(diving=f"{X}/rules/diving_rules.pdf", aqa7=f"{X}/rules/aqa7_rules.pdf", rg=f"{X}/code/rg/rg_rules.pdf",
            qevd=f"{X}/code/qevd_rules.pdf", skating=f"{X}/code/skating_rules.pdf")
c3_dive = None
ev = f"{X}/e7/ev_train_fd_tta_side_f0.json"
if os.path.exists(ev):
    E = json.load(open(ev)); jm = np.array([v["judge_mean"] for v in E.values()]); thr = np.quantile(jm, 0.9)
    acc = collections.defaultdict(list)
    for v in E.values():
        if v["judge_mean"] >= thr:
            for r in v["rules"]:
                if r.get("rho") is not None: acc[r["rule_id"]].append(r["verdict"] == "T")
    c3_dive = {k: float(np.mean(a)) for k, a in acc.items() if len(a) >= 10}
for ds, p in DOCS.items():
    R = json.load(open(glob.glob(f"{X}/compile/{ds}/compiled_*.json")[0]))
    tmp = {it["rule_id"]: it.get("temporal") for it in R["items"]}
    ref = {rid: (canon_got(g["got"], tmp.get(rid)), next(it for it in R["items"] if it["rule_id"] == rid)) for rid, g in R["grade"].items() if g.get("got") is not None}
    edited = {rid for rid, g in R["grade"].items() if not g.get("exact")}
    runs = []
    for f in sorted(glob.glob(f"{X}/e1out/{ds}/compiled_*.json")):
        Q = json.load(open(f)); t = {it["rule_id"]: it.get("temporal") for it in Q["items"]}
        runs.append({rid: canon_got(g["got"], t.get(rid)) for rid, g in Q["grade"].items() if g.get("got") is not None})
    runs += [{}] * (10 - len(runs))                 # a compile that failed to parse counts as disagreement
    OUT[ds] = evaluate(ds, ref, runs, edited, num(pdf(p)), SIGX, c3_dive if ds == "diving" else None, NUMX)
# ---------------- EgoExo (free-text keypoints: matched by text similarity within an exercise)
def ego_items(d):
    return {(ex, kp.get("keypoint", "")): kp for ex, v in d.items() if isinstance(v, dict) for kp in v.get("items", [])}
def ego_match(ref_keys, items):
    out = {}
    by_ex = collections.defaultdict(list)
    for (ex, t), it in items.items(): by_ex[ex].append((t, it))
    for ex, t in ref_keys:
        best = max(by_ex.get(ex, []), key=lambda c: difflib.SequenceMatcher(None, c[0].lower(), t.lower()).ratio(), default=None)
        if best and difflib.SequenceMatcher(None, best[0].lower(), t.lower()).ratio() >= 0.85: out[(ex, t)] = canon_item(best[1])
    return out
R = json.load(open(f"{X}/rules_egoexo_qwen38.json")); A = json.load(open(f"{X}/code/rules_egoexo_audited.json"))
RI = ego_items(R); ref = {k: (canon_item(it), it) for k, it in RI.items()}
AI = ego_items(A)
def _edited(k):
    ex, t = k; c = [(difflib.SequenceMatcher(None, tt.lower(), t.lower()).ratio(), it) for (e2, tt), it in AI.items() if e2 == ex]
    if not c: return True
    r, it = max(c, key=lambda z: z[0])
    return r < 0.85 or bool(it.get("audit_changed")) or str(it.get("visual", "")).startswith("audit:")
edited = {k for k in ref if _edited(k)}
runs = [ego_match(list(ref), ego_items(json.load(open(f)))) for f in sorted(glob.glob(f"{X}/e1out/egoexo/compiled_*.json"))]
runs += [{}] * (10 - len(runs))
gtext = " ".join(v.get("guidance", "") for v in R.values() if isinstance(v, dict))
OUT["egoexo"] = evaluate("egoexo", {("%s | %s" % k): v for k, v in ref.items()}, [{("%s | %s" % k): c for k, c in r.items()} for r in runs],
                         {"%s | %s" % k for k in edited}, num(gtext), SIGX, None, NUMX | num(open(f"{X}/code/e1/compile_egoexo.py").read()))
# ---------------- aerobics (matched by combination, eight-count, beats and source text)
sys.path.insert(0, f"{V2}/src")
try:
    from s5_stl import SCALE as AS; SIGA = set(AS)
except Exception: SIGA = {"elev", "joint", "between", "dist", "feet_sep", "shoulder_lift"}
akey = lambda it: (it.get("combo"), it.get("eight"), tuple(it.get("beats") or []), re.sub(r"\s+", "", it.get("text", "")))
REF = json.load(open(f"{V2}/outputs/s4/qwen3.8/compiled_front.json")); COR = json.load(open(f"{V2}/rules/corrections_v1.json"))
ref = {akey(it): (canon_item(it), it) for it in REF if it.get("predicates")}
REFPART = {akey(it): it.get("part") for it in REF}
edited = {akey(REF[int(k)]) for k, v in COR.items() if k.isdigit() and v.get("status") in ("fixed", "confirm")}
runs = []
for d in sorted(glob.glob(f"{V2}/outputs/s4/qwen*_e1_s*/compiled_front.json")):
    items = json.load(open(d)); mm = {}
    for k in ref:
        cand = [it for it in items if (it.get("combo"), it.get("eight"), tuple(it.get("beats") or [])) == k[:3]]
        part = REFPART.get(k); cand = [it for it in cand if it.get("part") == part] or cand   # same beats and body part
        best = max(cand, key=lambda it: difflib.SequenceMatcher(None, re.sub(r"\s+", "", it.get("text", "")), k[3]).ratio(), default=None)
        if best is not None and difflib.SequenceMatcher(None, re.sub(r"\s+", "", best.get("text", "")), k[3]).ratio() >= 0.3: mm[k] = canon_item(best)
    runs.append(mm)
runs += [{}] * (10 - len(runs))
anum = num(" ".join(it.get("text", "") for it in REF))
ALIB = num(open(f"{V2}/rules/predicate_library.md").read()) | num(open(f"{V2}/src/s4_compile_e1.py").read())
OUT["aerobics"] = evaluate("aerobics", {"%s-%s %s %s" % k: v for k, v in ref.items()}, [{"%s-%s %s %s" % k: c for k, c in r.items()} for r in runs],
                           {"%s-%s %s %s" % k for k in edited}, anum, SIGA, None, ALIB)
# ---------------- report
json.dump({k: dict(summary=s, rules=r) for k, (s, r) in OUT.items()}, open(f"{X}/e1out/e1_checks.json", "w"), indent=1, ensure_ascii=False, default=str)
tot = collections.Counter()
for k, (s, r) in OUT.items():
    print(json.dumps(s, ensure_ascii=False, default=int))
    for kk in ("n_rules", "edited", "flagged", "tp"): tot[kk] += s[kk]
print("TOTAL", dict(tot), "recall=%.2f precision=%.2f flag_rate=%.2f" % (tot["tp"] / tot["edited"], tot["tp"] / tot["flagged"], tot["flagged"] / tot["n_rules"]))
for k, (s, r) in OUT.items():
    for x in r:
        if x["edited"] or x["c1"] or x["c2"] or x["c3"]:
            print(k, "|", x["rid"][:60], "| edited" if x["edited"] else "| -", "| agree=%.2f/%.2f" % (x["agree"], x["sagree"]), "C1" if x["c1"] else "", "C2%s" % x["c2_why"] if x["c2"] else "", "C3(%.2f)" % x["c3_pass"] if x["c3"] else "")
