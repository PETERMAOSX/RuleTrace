"""Rule evaluation on Fis-V (500 programs): whole-program windows.
Usage: [FALL_H= FALL_T= FALL_LEN=] python fisv_eval.py <figure_skating dir> <pose dir> <out.json>"""
import json, os, sys
import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr, mannwhitneyu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FD_ROOT", os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/finediving/"))
import dive_eval as E
E.SIGKIND.update(thigh_elev_max="angle", trunk_lean="angle", hip_height="ratio")
ROOT, PD, OUT = sys.argv[1:4]


class Sig2(E.Sig):
    def get(self, name):
        K = self.K
        if name == "thigh_elev_max":                     # thigh angle above horizontal (image y points down), max of both legs
            out = []
            for h, k in ((11, 13), (12, 14)):
                v = K[:, k] - K[:, h]; out.append(np.degrees(np.arcsin(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))))
            return np.fmax(*out), self.ok(11, 13) | self.ok(12, 14)
        if name == "wrist_over_head":                    # min over wrists of (nose_y - wrist_y) / torso; > 0 = above the head
            return np.fmin(K[:, 0, 1] - K[:, 9, 1], K[:, 0, 1] - K[:, 10, 1]) / self.torso, self.ok(0, 9, 10)
        if name == "wrist_below_knee":
            return (np.fmax(K[:, 9, 1], K[:, 10, 1]) - np.fmin(K[:, 13, 1], K[:, 14, 1])) / self.torso, self.ok(9, 10, 13, 14)
        if name == "feet_sep":
            return np.linalg.norm(K[:, 15] - K[:, 16], axis=1) / (np.linalg.norm(K[:, 11] - K[:, 12], axis=1) + 1e-8), self.ok(11, 12, 15, 16)
        if name == "trunk_lean":
            v = self.sh - self.hp
            return np.degrees(np.arccos(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))), self.ok(5, 6, 11, 12)
        if name in ("knee_L", "knee_R"):
            a, b, c = (11, 13, 15) if name == "knee_L" else (12, 14, 16)
            return E.ang(K[:, a], K[:, b], K[:, c]), self.ok(a, b, c)
        if name in ("cross_L", "cross_R"):               # wrist beyond the body midline towards the other side, in torso units
            mid = (self.sh[:, 0] + self.hp[:, 0]) / 2
            w, s = (9, 5) if name == "cross_L" else (10, 6)
            side = np.sign(K[:, s, 0] - mid)
            return -side * (K[:, w, 0] - mid) / self.torso, self.ok(5, 6, 11, 12, w)
        return super().get(name)


import csv
ROWS = [r for r in csv.DictReader(open(f"{ROOT}/fs_dataset.csv")) if r["number"].strip().isdigit() and all((r.get(c) or "").strip() for c in ("total", "tes", "pcs"))]
LAB = {int(r["number"]): (float(r["total"]), float(r["tes"]), float(r["pcs"]), int(float(r["ded"] or 0))) for r in ROWS}


class Sig3(Sig2):
    def get(self, name):
        K = self.K
        if name == "hip_height":                         # hips above ankles, torso units (image y down)
            return ((K[:, 15, 1] + K[:, 16, 1]) / 2 - self.hp[:, 1]) / self.torso, self.ok(11, 12, 15, 16)
        return super().get(name)


RULES = [
 dict(rule_id="FS2", temporal="F", text="燕式/蹲转：蹲转时大腿接近与冰面平行（膝角 ≤ 100°、髋部降低）",
      predicates=[{"signal": "knee_min", "op": "le", "value": 100}, {"signal": "hip_height", "op": "le", "value": 1.2}]),
 dict(rule_id="FS3", temporal="F", text="燕式转：躯干与浮腿接近水平（躯干前倾 ≥ 70°，浮腿抬至髋部高度，支撑腿伸直）",
      predicates=[{"signal": "trunk_lean", "op": "ge", "value": 70}, {"signal": "thigh_elev_max", "op": "ge", "value": -15}, {"signal": "knee_max", "op": "ge", "value": 150}]),
 dict(rule_id="FS4", temporal="F", text="燕式步/伸展：浮腿高于髋部", predicates=[{"signal": "thigh_elev_max", "op": "ge", "value": 10}]),
]


FALL_H, FALL_T, FALL_LEN = float(os.environ.get("FALL_H", "0.5")), float(os.environ.get("FALL_T", "50")), int(os.environ.get("FALL_LEN", "4"))


def falls(sg, S, min_len=FALL_LEN):
    """frames lying on the ice: hips near ankle height and trunk far from vertical, for >= min_len consecutive sampled frames
    (strict variant: FALL_H=0.3 FALL_T=60 FALL_LEN=6)"""
    h, oh = sg.get("hip_height"); t, ot = sg.get("trunk_lean")
    lying = oh & ot & (h < FALL_H) & (t > FALL_T)
    runs, cur = 0, 0
    for x in lying:
        cur = cur + 1 if x else 0
        if cur == min_len: runs += 1
    return runs, float(np.nanmin(np.where(oh & ot, np.maximum(h - FALL_H, (FALL_T - t) / 90), np.nan))) if (oh & ot).any() else None


res = {}
for num in sorted(LAB):
    f = f"{PD}/videos__{num}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); K, S = z["k2d"].astype(float), z["score"].astype(float); S = E.reject_outliers(K, S); n = len(K)
    sg = Sig3(K, S, np.zeros(n)); W = np.ones(n, bool)
    out = []
    for r in RULES:
        e, _ = E.evaluate_rule(sg, r, W); e["rule_id"] = r["rule_id"]; out.append(e)
    nf, margin = falls(sg, S)
    tot, tes, pcs, ded = LAB[num]
    res[str(num)] = dict(score=tot, tes=tes, pcs=pcs, deductions=ded, rules=out, falls=nf, fall_margin=margin, pose_conf=float(np.mean(S[:, :17])))
json.dump(res, open(OUT, "w"), indent=0)
ks = sorted(res); y = np.array([res[k]["score"] for k in ks]); d = np.array([res[k]["deductions"] for k in ks]); fl = np.array([res[k]["falls"] for k in ks])
sig = lambda x: 1 / (1 + np.exp(-x))
comp = np.array([np.mean([sig(r["rho"] / .5) for r in res[k]["rules"] if r["rho"] is not None] or [np.nan]) for k in ks])
ok = ~np.isnan(comp)
tes = np.array([res[k]["tes"] for k in ks]); pcs = np.array([res[k]["pcs"] for k in ks])
summ = dict(n=len(ks), rho_rules_tes=float(spearmanr(tes[ok], comp[ok])[0]), rho_rules_pcs=float(spearmanr(pcs[ok], comp[ok])[0]), rho_falls_tes=float(spearmanr(tes, -fl)[0]), rho_rules_score=float(spearmanr(y[ok], comp[ok])[0]), rho_falls_score=float(spearmanr(y, -fl)[0]),
            auc_falls_deduction=float(mannwhitneyu(fl[d > 0], fl[d == 0]).statistic / ((d > 0).sum() * (d == 0).sum())) if (d > 0).any() else None,
            n_deducted=int((d > 0).sum()), mean_falls_detected=float(fl.mean()), fall_params=[FALL_H, FALL_T, FALL_LEN])
fm = np.array([res[k]["fall_margin"] if res[k]["fall_margin"] is not None else np.nan for k in ks]); mm = ~np.isnan(fm)
summ["auc_fallmargin_deduction"] = float(mannwhitneyu(-fm[mm & (d > 0)], -fm[mm & (d == 0)]).statistic / ((mm & (d > 0)).sum() * (mm & (d == 0)).sum())) if (mm & (d > 0)).any() else None
for j, r in enumerate(RULES):
    v = np.array([res[k]["rules"][j]["rho"] if res[k]["rules"][j]["rho"] is not None else np.nan for k in ks]); m = ~np.isnan(v)
    summ[r["rule_id"]] = dict(coverage=float(m.mean()), pass_rate=float(np.mean(v[m] > 0)), rho=float(spearmanr(y[m], v[m])[0]) if m.sum() > 10 else None)
print(json.dumps(summ, indent=1)); json.dump(summ, open(OUT.replace(".json", "_summary.json"), "w"), indent=1)
