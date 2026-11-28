"""S6a: pre-specified aggregation (weights fixed a priori, never fitted to teacher scores) + E1 evaluation.

S_rule   = 100 * mean_{assessable rule instances} sigma(rho / 0.5)      (STL robustness, visual checks 1/0)
S_rhythm = 100 * fraction of counts with |delta| <= T/4                   (on-beat within a quarter beat)
S_form   = 100 * mean_{all in-video counts} (1 - cost_to_exemplar)        (cosine similarity to the document exemplar R05;
           the label-free DBA consensus is kept as an ablation: it absorbs common errors and is far worse for form)
S        = 0.5 S_rule + 0.25 S_rhythm + 0.25 S_form ;  coverage = assessable / all rule instances
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr, kendalltau
from common import ROOT, DUPS, grade

W = dict(rule=0.5, rhythm=0.25, form=0.25)
EXCLUDE = {"R05"} | DUPS  # exemplar used for calibration + byte-identical duplicates


def sig(x):
    return 1 / (1 + np.exp(-x))


def visual_verdicts(v, model="qwen3.8_v3"):
    out = {}
    for f in (ROOT / "outputs/s5b" / model / v).glob("e*.json"):
        d = json.loads(f.read_text())
        for c in d.get("visual_checks", []):
            out[(c.get("rule_id"), c.get("count"))] = c.get("verdict")
    return out


def score_video(v, stl, A, use_visual=True):
    T = A["beat_period"] if "beat_period" in A else 0.4346
    counts = A["videos"][v]["counts"]
    vis = visual_verdicts(v) if use_visual else {}
    us, n_all, n_ok = [], 0, 0
    for e in stl[v]:
        n_all += 1
        if e["verdict"] in ("T", "F") and e["rho"] is not None:
            us.append(sig(e["rho"] / 0.5)); n_ok += 1
        elif e["verdict"] == "visual":
            vv = vis.get((e["rule_id"], e["count"]))
            if vv in ("T", "F"):
                us.append(1.0 if vv == "T" else 0.0); n_ok += 1
    inv = [c for c in counts if c["status"] != "out_of_video"]
    rhythm = np.mean([abs(c["delta"]) <= T / 4 for c in inv])
    FE = getattr(score_video, "_fe", None)
    if FE is None:
        p = ROOT / "outputs/s6_form_exemplar.json"
        FE = score_video._fe = json.loads(p.read_text()) if p.exists() else {}
    if v in FE and not getattr(score_video, "dba_form", False):
        form = FE[v]["form_ex"] / 100
    else:
        form = np.mean([1 - c["cost"] for c in inv if c["cost"] is not None])
    s_rule = 100 * np.mean(us)
    comp = dict(rule=s_rule, rhythm=100 * rhythm, form=100 * form)
    comp["total"] = sum(W[k] * comp[k] for k in W)
    comp["coverage"] = n_ok / n_all
    return comp


def main(stl_file="outputs/s5a_stl_cal.json", align_file="outputs/s3_alignment.json", tag=""):
    stl = json.loads((ROOT / stl_file).read_text())
    A = json.loads((ROOT / align_file).read_text())
    vids = sorted(v for v in stl if v not in EXCLUDE)
    S = {v: score_video(v, stl, A) for v in vids}
    teacher = np.array([grade(v) for v in vids])
    rows = []
    for k in ("rule", "rhythm", "form", "total"):
        x = np.array([S[v][k] for v in vids])
        rho, p = spearmanr(teacher, x); tau, _ = kendalltau(teacher, x)
        # bootstrap CI over videos
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            i = rng.integers(0, len(vids), len(vids))
            if len(set(teacher[i])) > 2:
                bs.append(spearmanr(teacher[i], x[i])[0])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append((k, rho, lo, hi, p, tau))
        print(f"{k:7s} SRCC {rho:.3f} [95% CI {lo:.2f}, {hi:.2f}]  p={p:.2g}  Kendall {tau:.3f}")
    print(f"n={len(vids)} videos; mean coverage {np.mean([S[v]['coverage'] for v in vids])*100:.1f}%")
    (ROOT / f"outputs/s6_scores{tag}.json").write_text(json.dumps(dict(weights=W, excluded=sorted(EXCLUDE), scores=S,
        e1=[dict(component=r[0], srcc=r[1], ci=[r[2], r[3]], p=r[4], kendall=r[5]) for r in rows]), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
