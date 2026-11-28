"""DRS-lite (learned credit temperature + non-negative, hence monotone, weights on rule-group credits) trained on the
official train split of a dataset and evaluated on its test split; compared with zero-shot compliance and unconstrained GBM.
Usage: python drs_xds.py mtlaqa <ev_mtlaqa.json> <out.json>
       python drs_xds.py fisv <ev_fisv.json> <fisv dir> <out.json>"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))
DS = sys.argv[1]; EV = json.load(open(sys.argv[2]))
if DS == "mtlaqa":
    OUT = sys.argv[3]
    GROUP = {"D1": "takeoff", "D2": "position", "D3": "position", "D4": "position", "D5": "position", "D6": "legs", "D7": "legs", "D8": "entry_body", "D9": "entry_body"}
    keys = sorted(EV); y = np.array([EV[k]["exe"] for k in keys]); te = np.array([EV[k]["test"] for k in keys])
    rows = [{r["rule_id"]: r["rho"] for r in EV[k]["rules"] if r["rho"] is not None} for k in keys]
elif DS == "rg":
    OUT = sys.argv[3]
    GROUP = {"R1": "amplitude", "R2": "legs", "R3": "legs", "R4": "balance", "R5": "balance"}
    keys = sorted(EV); y = np.array([EV[k]["E"] for k in keys]); te = np.array([EV[k]["split"] == "test" for k in keys])
    rows = [{r["rule_id"]: r["rho"] for r in EV[k]["rules"] if r["rho"] is not None} for k in keys]
else:
    FD, OUT = sys.argv[3:5]
    GROUP = {"FS2": "spin", "FS3": "spin", "FS4": "spiral", "FALL": "falls"}
    test_ids = {l.split()[0] for l in open(f"{FD}/test_dataset.txt") if l.strip()}
    keys = sorted(EV, key=int); y = np.array([EV[k]["tes"] for k in keys]); te = np.array([k in test_ids for k in keys])
    rows = [dict({r["rule_id"]: r["rho"] for r in EV[k]["rules"] if r["rho"] is not None},
                 **({"FALL": EV[k]["fall_margin"] / 0.15} if EV[k]["fall_margin"] is not None else {})) for k in keys]   # no fall: margin > 0
RULES = sorted(GROUP); GROUPS = sorted(set(GROUP.values()))
R = np.array([[row.get(r, np.nan) for r in RULES] for row in rows], float)


def group_feats(R, tau):
    U = sig(R / tau); F = np.full((len(R), len(GROUPS)), np.nan)
    for g, name in enumerate(GROUPS):
        with np.errstate(all="ignore"):
            F[:, g] = np.nanmean(U[:, [RULES.index(r) for r in RULES if GROUP[r] == name]], 1)
    return F


class DRSLite:
    def fit(self, R, y):
        unpack = lambda th: (np.exp(th[0]), np.log1p(np.exp(th[1:1 + len(GROUPS)])), th[-1])
        def pred(th, R, stats=None):
            tau, w, b = unpack(th); F = group_feats(R, tau)
            mu = np.nanmean(F, 0) if stats is None else stats[0]; sd = (np.nanstd(F, 0) + 1e-6) if stats is None else stats[1]
            return b + np.where(np.isnan(F), 0.0, (F - mu) / sd) @ w, (mu, sd)
        ys = y.std()
        def loss(th):
            e = (pred(th, R)[0] - y) / ys; d = 1.0
            return np.mean(np.where(abs(e) < d, 0.5 * e ** 2, d * (abs(e) - 0.5 * d))) + 0.5 * (th[0] - np.log(0.5)) ** 2 + 1e-3 * np.sum(th[1:-1] ** 2)
        self.th = minimize(loss, np.r_[np.log(0.5), np.zeros(len(GROUPS)), y.mean()], method="L-BFGS-B").x
        _, self.stats = pred(self.th, R); self._pred = pred; self.tau, self.w, self.b = unpack(self.th); return self
    def predict(self, R): return self._pred(self.th, R, self.stats)[0]


def ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); b = [spearmanr(y[i], p[i])[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]


tr = ~te; res = dict(dataset=DS, n_train=int(tr.sum()), n_test=int(te.sum()), rules=RULES)
zs = np.nanmean(sig(R / 0.5), 1); ok = te & ~np.isnan(zs)
res["zero_shot"] = dict(rho=float(spearmanr(y[ok], zs[ok])[0]), ci=ci(y[ok], zs[ok]))
m = DRSLite().fit(R[tr], y[tr]); p = m.predict(R[te])
res["drs_lite"] = dict(rho=float(spearmanr(y[te], p)[0]), ci=ci(y[te], p), mae=float(np.mean(abs(p - y[te]))), mae_const=float(np.mean(abs(y[tr].mean() - y[te]))),
                       tau=float(m.tau), weights=dict(zip(GROUPS, map(float, m.w))))
Xf = np.where(np.isnan(R), np.nan_to_num(np.nanmean(R[tr], 0)), R)
g = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(Xf[tr], y[tr]); pg = g.predict(Xf[te])
res["gbm"] = dict(rho=float(spearmanr(y[te], pg)[0]), ci=ci(y[te], pg))
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
