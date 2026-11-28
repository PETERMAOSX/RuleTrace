"""Zero-shot + 5-fold few-shot analysis per AQA-7 sport. Usage: python analyze_aqa7.py ev_aqa7.json out.json"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
from scipy.optimize import minimize
D = json.load(open(sys.argv[1])); OUT = sys.argv[2]
sig = lambda x: 1 / (1 + np.exp(-x))


def boot(y, x, n=2000):
    rng = np.random.default_rng(0); b = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0: b.append(spearmanr(y[i], x[i])[0])
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def drs_cv(R, y, k=5, seed=0):
    """non-negative weights on per-rule credits sigma(rho/tau) (learned tau), 5-fold CV predictions"""
    def feats(R, tau, mu=None):
        F = np.where(np.isnan(R), np.nan, sig(R / tau)); mu = np.nanmean(F, 0) if mu is None else mu
        return np.where(np.isnan(F), mu, F), mu
    def fit(R, y):
        def loss(th):
            tau = np.exp(th[0]); w = np.log1p(np.exp(th[1:-1])); F, _ = feats(R, tau); sd = F.std(0) + 1e-6
            p = th[-1] + ((F - F.mean(0)) / sd) @ w; e = p - y
            return np.mean(e ** 2) + 0.5 * (th[0] - np.log(.5)) ** 2 + 1e-2 * np.sum(th[1:-1] ** 2)
        th = minimize(loss, np.r_[np.log(.5), np.zeros(R.shape[1]), y.mean()], method="L-BFGS-B").x
        tau = np.exp(th[0]); F, mu = feats(R, tau)
        return lambda Rn: th[-1] + ((feats(Rn, tau, mu)[0] - F.mean(0)) / (F.std(0) + 1e-6)) @ np.log1p(np.exp(th[1:-1]))
    idx = np.random.default_rng(seed).permutation(len(y)); p = np.zeros(len(y))
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f); p[f] = fit(R[tr], y[tr])(R[f])
    return p


res = {}
for sport in ("diving", "gym_vault", "trampoline"):
    ks = sorted(k for k, v in D.items() if v["sport"] == sport)
    if not ks: continue
    ids = sorted({r["rule_id"] for k in ks for r in D[k]["rules"]}, key=lambda s: int(s[1:]))
    y = np.array([D[k]["score"] for k in ks]); R = np.full((len(ks), len(ids)), np.nan)
    for i, k in enumerate(ks):
        acc = {}
        for r in D[k]["rules"]:
            if r["verdict"] in ("T", "F") and r["rho"] is not None: acc.setdefault(r["rule_id"], []).append(r["rho"])
        for rid, v in acc.items(): R[i, ids.index(rid)] = np.mean(v)
    zs = np.nanmean(sig(R / .5), 1); ok = ~np.isnan(zs)
    out = dict(n=len(ks), n_scored=int(ok.sum()), coverage=float(np.mean(~np.isnan(R))),
               zero_shot=dict(rho=float(spearmanr(y[ok], zs[ok])[0]), ci=boot(y[ok], zs[ok])),
               per_rule={rid: dict(coverage=float(np.mean(~np.isnan(R[:, j]))),
                                   rho=float(spearmanr(y[~np.isnan(R[:, j])], R[~np.isnan(R[:, j]), j])[0]) if (~np.isnan(R[:, j])).sum() > 10 else None)
                         for j, rid in enumerate(ids)})
    if sport == "trampoline":
        out["elements_mean"] = float(np.mean([D[k].get("n_elements", 0) for k in ks]))
    keep = np.mean(~np.isnan(R), 0) > 0.2
    if ok.sum() > 20 and keep.any():
        p = drs_cv(R[ok][:, keep], y[ok]); e = p - y[ok]
        out["few_shot_cv"] = dict(rho=float(spearmanr(y[ok], p)[0]), MAE=float(np.mean(abs(e))),
                                  MAE_const=float(np.mean(abs(y[ok] - y[ok].mean()))))
    res[sport] = out
json.dump(res, open(OUT, "w"), indent=1)
for s, v in res.items():
    print(s, {k: v[k] for k in v if k != "per_rule"})
