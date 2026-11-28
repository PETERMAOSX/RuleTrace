"""Interpretable routine-level features from the RuleBeat outputs (no MLLM needed, identical in study and demo).

Each feature has a known direction (higher = better), which the calibrator enforces with non-negative weights."""
import json
import numpy as np

PARTS = ("arm", "leg")


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def extract(stl, R, counts, form_per_count, T):
    """stl: list of evaluate() records; R: rule instances; counts: alignment counts; form_per_count: cost to exemplar (nan out of video)."""
    part = {(r["rule_id"], r["count"]): r["part"] for r in R}
    tf = [e for e in stl if e["verdict"] in ("T", "F") and e.get("rho") is not None]
    rho = np.array([e["rho"] for e in tf]) if tf else np.zeros(1)
    f = {}
    f["rule_soft"] = float(np.mean(sig(rho / 0.5)))                       # current definition (temperature 0.5)
    f["rule_soft2"] = float(np.mean(sig(rho / 2.0)))                      # softer: partial credit for near misses
    f["rule_pass"] = float(np.mean(rho > 0))
    f["rule_tanh"] = float(np.mean(np.tanh(rho)))
    f["near_miss"] = float(np.mean(rho > -1.0))                           # within one tolerance of the standard
    for p in PARTS:
        r_p = [sig(e["rho"] / 2.0) for e in tf if part.get((e["rule_id"], e["count"])) == p]
        f[f"rule_{p}"] = float(np.mean(r_p)) if r_p else f["rule_soft2"]
    nonvis = [e for e in stl if e["verdict"] != "visual"]
    f["coverage"] = len(tf) / max(1, len(nonvis))
    inv = [c for c in counts if c["status"] != "out_of_video"]
    d = np.array([c["delta"] for c in inv])
    f["rhythm_hard"] = float(np.mean(np.abs(d) <= T / 4))
    f["rhythm_soft"] = float(np.mean(np.exp(-0.5 * (d / (T / 2)) ** 2)))   # Gaussian credit, sigma = half a beat
    f["lag_consistency"] = float(np.exp(-np.std(d) / 0.1))                # steady timing (1 = constant lag)
    c = np.array([x for x in form_per_count if x is not None and not np.isnan(x)])
    sim = 1 - c
    f["form"] = float(np.mean(sim))
    f["form_p20"] = float(np.percentile(sim, 20))                          # the worst fifth of counts
    tc = np.array([x["cost"] for x in inv if x.get("cost") is not None])
    f["template_fit"] = float(1 - np.mean(tc))
    f["completeness"] = len(inv) / len(counts)
    return f


NAMES = ["rule_soft", "rule_soft2", "rule_pass", "rule_tanh", "near_miss", "rule_arm", "rule_leg", "coverage",
         "rhythm_hard", "rhythm_soft", "lag_consistency", "form", "form_p20", "template_fit", "completeness"]
