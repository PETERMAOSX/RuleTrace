"""Zero-shot and few-shot analysis of the diving rule evaluation. Usage: python analyze_fd.py ev_train.json ev_test.json rules.json out.json"""
import json, sys
import numpy as np
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import minimize

TR, TE, RU = (json.load(open(f)) for f in sys.argv[1:4]); OUT = sys.argv[4]
RULES = [r["rule_id"] for r in RU["rules"]]
GROUP = {"D1": "takeoff", "D2": "position", "D3": "position", "D4": "position", "D5": "position", "D6": "legs", "D7": "legs",
         "D8": "entry_body", "D9": "entry_body", "D10": "entry_arms", "D11": "entry_arms", "D12": "splash"}
GROUPS = ["takeoff", "position", "legs", "entry_body", "entry_arms", "splash"]
sig = lambda x: 1 / (1 + np.exp(-x))


def boot_ci(y, x, n=2000, seed=0):
    rng = np.random.default_rng(seed); b = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if np.ptp(x[i]) > 0: b.append(spearmanr(y[i], x[i])[0])
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def table(D):
    keys = sorted(D); y = np.array([D[k]["judge_mean"] for k in keys])
    R = np.full((len(keys), len(RULES)), np.nan)
    for i, k in enumerate(keys):
        for r in D[k]["rules"]:
            if r["verdict"] in ("T", "F") and r["rho"] is not None:
                R[i, RULES.index(r["rule_id"])] = r["rho"]
    meta = dict(dd=np.array([D[k]["dd"] for k in keys]), score=np.array([D[k]["score"] for k in keys]),
                pos=[D[k]["pos"] for k in keys], conf=np.array([D[k]["pose_conf"] for k in keys]))
    return keys, y, R, meta


def zero_shot(R, tau=0.5):
    U = sig(R / tau); return np.nanmean(U, 1), np.mean(~np.isnan(R), 1)


def group_feats(R, tau):
    U = sig(R / tau); F = np.full((len(R), len(GROUPS)), np.nan)
    for g, name in enumerate(GROUPS):
        cols = [RULES.index(r) for r in RULES if GROUP[r] == name]
        with np.errstate(all="ignore"):
            F[:, g] = np.nanmean(U[:, cols], 1)
    return F


class DRSLite:
    """learned credit temperature tau, non-negative weights on per-phase credits (monotone), missing -> training mean"""
    def fit(self, R, y):
        def unpack(th): return np.exp(th[0]), np.log1p(np.exp(th[1:1 + len(GROUPS)])), th[-1]
        def pred(th, R, stats=None):
            tau, w, b = unpack(th); F = group_feats(R, tau)
            mu = np.nanmean(F, 0) if stats is None else stats[0]; sd = (np.nanstd(F, 0) + 1e-6) if stats is None else stats[1]
            Z = np.where(np.isnan(F), 0.0, (F - mu) / sd)
            return b + Z @ w, (mu, sd)
        def loss(th):
            p, _ = pred(th, R); e = p - y; d = 1.0
            return np.mean(np.where(abs(e) < d, 0.5 * e ** 2, d * (abs(e) - 0.5 * d))) + 0.5 * (th[0] - np.log(0.5)) ** 2 + 1e-3 * np.sum(th[1:-1] ** 2)
        th0 = np.r_[np.log(0.5), np.zeros(len(GROUPS)), y.mean()]
        self.th = minimize(loss, th0, method="L-BFGS-B").x
        _, self.stats = pred(self.th, R); self._pred = pred
        self.tau, self.w, self.b = unpack(self.th)
        return self

    def predict(self, R):
        return self._pred(self.th, R, self.stats)[0]


def metrics(y, p):
    e = p - y
    return dict(MAE=float(np.mean(abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))), rho=float(spearmanr(y, p)[0]), r=float(pearsonr(y, p)[0]))


ktr, ytr, Rtr, mtr = table(TR); kte, yte, Rte, mte = table(TE)
res = dict(n_train=len(ktr), n_test=len(kte))
# ---- zero-shot
zs, cov = zero_shot(Rte); ok = ~np.isnan(zs)
res["zero_shot"] = dict(rho=float(spearmanr(yte[ok], zs[ok])[0]), ci=boot_ci(yte[ok], zs[ok]), n=int(ok.sum()), coverage=float(np.mean(cov)))
res["zero_shot_total"] = dict(rho_score=float(spearmanr(mte["score"][ok], zs[ok] * mte["dd"][ok])[0]),
                              rho_dd_only=float(spearmanr(mte["score"], mte["dd"])[0]))
# per rule
pr = {}
for j, r in enumerate(RULES):
    m = ~np.isnan(Rte[:, j])
    pr[r] = dict(n=int(m.sum()), coverage=float(m.mean()), pass_rate=float(np.mean(Rte[m, j] > 0)) if m.any() else None,
                 rho=float(spearmanr(yte[m], Rte[m, j])[0]) if m.sum() > 10 and np.ptp(Rte[m, j]) > 0 else None)
res["per_rule"] = pr
# by position
res["by_position"] = {p: dict(n=int(sum(1 for q in mte["pos"] if q == p)),
                              rho=float(spearmanr(yte[ok & (np.array(mte["pos"]) == p)], zs[ok & (np.array(mte["pos"]) == p)])[0]))
                      for p in ("pike", "tuck", "straight", "free") if sum(1 for q in mte["pos"] if q == p) > 10}
# ---- few-shot: DRS-lite trained on train split, evaluated on test
m = DRSLite().fit(Rtr, ytr); p = m.predict(Rte)
res["drs_lite"] = dict(test=metrics(yte, p), tau=float(m.tau), weights=dict(zip(GROUPS, map(float, m.w))), bias=float(m.b),
                       rho_score=float(spearmanr(mte["score"], p * 3 * mte["dd"])[0]))
res["const"] = dict(test=metrics(yte, np.full_like(yte, ytr.mean()) + 1e-9 * np.arange(len(yte))))
# learning curve: n graded training clips
lc = {}
rng = np.random.default_rng(0)
for n in (10, 25, 50, 100, 200, 400, 800, len(ytr)):
    vals = []
    for s in range(5 if n < len(ytr) else 1):
        idx = rng.choice(len(ytr), n, replace=False) if n < len(ytr) else np.arange(len(ytr))
        mm = DRSLite().fit(Rtr[idx], ytr[idx]); pp = mm.predict(Rte); vals.append(metrics(yte, pp))
    lc[n] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
res["learning_curve"] = lc
# unconstrained baselines on the same features
try:
    from sklearn.linear_model import RidgeCV
    from sklearn.ensemble import GradientBoostingRegressor
    def F(R): 
        X = np.c_[group_feats(R, 0.5), np.mean(~np.isnan(R), 1)]; return X
    Xtr, Xte = F(Rtr), F(Rte); mu = np.nanmean(Xtr, 0); Xtr = np.where(np.isnan(Xtr), mu, Xtr); Xte = np.where(np.isnan(Xte), mu, Xte)
    res["ridge"] = dict(test=metrics(yte, RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(Xtr, ytr).predict(Xte)))
    res["gbm"] = dict(test=metrics(yte, GradientBoostingRegressor(random_state=0, n_estimators=200, max_depth=2, learning_rate=0.05).fit(Xtr, ytr).predict(Xte)))
except Exception as e:
    res["baseline_error"] = str(e)
res["pred_test"] = dict(zip(kte, zip(yte.tolist(), p.tolist(), [None if np.isnan(z) else float(z) for z in zs])))
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("pred_test", "per_rule")}, indent=1))
print("per-rule:", {k: (v["coverage"] and round(v["coverage"], 2), v["rho"] and round(v["rho"], 2)) for k, v in pr.items()})
