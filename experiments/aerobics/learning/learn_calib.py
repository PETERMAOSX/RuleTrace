"""Learned score calibration: map interpretable RuleBeat features to the teacher's 60-100 scale.

Model family: monotone ridge regression = non-negative weights on standardized features (every feature has
'higher is better'), plus intercept; ridge strength chosen by inner leave-one-out on the training set only.
Evaluation: (1) a fixed stratified train/test split (20 / 8), (2) leave-one-out over all 28, (3) 500 random 70/30 splits.
Usage: python learn_calib.py features.json out_dir
"""
import json, sys, itertools
import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

F = json.load(open(sys.argv[1])); OUT = sys.argv[2]
vids = sorted(F); y = np.array([F[v]["teacher"] for v in vids], float)
NAMES = list(next(iter(F.values()))["features"])
X_all = np.array([[F[v]["features"][k] for k in NAMES] for v in vids])
col = {k: i for i, k in enumerate(NAMES)}


def fit_nn_ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd; ym = y.mean()
    A = np.vstack([Z, np.sqrt(lam) * np.eye(Z.shape[1])]); b = np.concatenate([y - ym, np.zeros(Z.shape[1])])
    w, _ = nnls(A, b)
    return dict(mu=mu, sd=sd, w=w, b=ym)


def predict(m, X):
    return np.clip(m["b"] + ((X - m["mu"]) / m["sd"]) @ m["w"], 50, 100)


LAMS = [0.3, 1, 3, 10, 30]


def fit_cv(X, y):
    """choose lambda by inner leave-one-out MAE, then refit on all training data"""
    best = None
    for lam in LAMS:
        err = []
        for i in range(len(y)):
            tr = np.arange(len(y)) != i
            err.append(abs(predict(fit_nn_ridge(X[tr], y[tr], lam), X[i:i + 1])[0] - y[i]))
        if best is None or np.mean(err) < best[0]:
            best = (np.mean(err), lam)
    m = fit_nn_ridge(X, y, best[1]); m["lam"] = best[1]
    return m


FEATS = {
    "M2: 3 components (current)": ["rule_soft", "rhythm_hard", "form"],
    "M3: soft components": ["rule_soft2", "rhythm_soft", "lag_consistency", "form", "form_p20"],
    "M4: all interpretable features": NAMES,
    "M5: body-part + soft": ["rule_arm", "rule_leg", "near_miss", "rhythm_soft", "lag_consistency", "form", "form_p20", "coverage"],
}


def current_total(X):
    return 100 * (0.5 * X[:, col["rule_soft"]] + 0.25 * X[:, col["rhythm_hard"]] + 0.25 * X[:, col["form"]])


def models():
    yield "M0: current score (no learning)", None, lambda Xtr, ytr, Xte: current_total(Xte)
    yield "Mean of training scores", None, lambda Xtr, ytr, Xte: np.full(len(Xte), ytr.mean())
    def lincal(Xtr, ytr, Xte):
        a, b = np.polyfit(current_total(Xtr), ytr, 1); return np.clip(a * current_total(Xte) + b, 50, 100)
    yield "M1: linear rescaling of current score", None, lincal
    for name, fs in FEATS.items():
        idx = [col[k] for k in fs]
        yield name, fs, (lambda idx: lambda Xtr, ytr, Xte: predict(fit_cv(Xtr[:, idx], ytr), Xte[:, idx]))(idx)


def metrics(yt, yp):
    e = yp - yt
    return dict(MAE=float(np.mean(abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))), within5=float(np.mean(abs(e) <= 5)),
                within10=float(np.mean(abs(e) <= 10)), rho=float(spearmanr(yt, yp)[0]) if len(set(np.round(yp, 6))) > 1 else float("nan"))


# fixed stratified split: sort by teacher score, every 3rd-4th video goes to test (8 of 28)
order = np.argsort(y + np.arange(len(y)) * 1e-3)
test_idx = np.sort(order[[1, 5, 8, 12, 15, 19, 22, 26]])
train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
res = {"split": dict(train=[vids[i] for i in train_idx], test=[vids[i] for i in test_idx]), "models": {}}
rng = np.random.default_rng(0)
splits = []
for _ in range(500):
    p = rng.permutation(len(y)); splits.append((np.sort(p[:20]), np.sort(p[20:])))
for name, fs, fn in models():
    r = {}
    yp = fn(X_all[train_idx], y[train_idx], X_all[test_idx]); r["fixed"] = metrics(y[test_idx], yp); r["fixed_pred"] = yp.tolist()
    loo = np.array([fn(X_all[np.arange(len(y)) != i], y[np.arange(len(y)) != i], X_all[i:i + 1])[0] for i in range(len(y))])
    r["loo"] = metrics(y, loo); r["loo_pred"] = loo.tolist()
    mae = [metrics(y[te], fn(X_all[tr], y[tr], X_all[te]))["MAE"] for tr, te in splits]
    r["random_MAE_mean"] = float(np.mean(mae)); r["random_MAE_p90"] = float(np.percentile(mae, 90))
    res["models"][name] = r
    print(f"{name:42s} fixed-test MAE {r['fixed']['MAE']:5.1f} (±10: {r['fixed']['within10']*100:3.0f}%)  "
          f"LOO MAE {r['loo']['MAE']:5.1f} RMSE {r['loo']['RMSE']:5.1f} rho {r['loo']['rho']:.2f} ±5 {r['loo']['within5']*100:3.0f}% ±10 {r['loo']['within10']*100:3.0f}%  "
          f"random MAE {r['random_MAE_mean']:.1f}", flush=True)
# final model: fit the chosen feature set on ALL 28 videos for deployment
best = min((k for k in res["models"] if k.startswith("M") and k[1] in "2345"), key=lambda k: res["models"][k]["loo"]["MAE"])
fs = FEATS[best]; idx = [col[k] for k in fs]
m = fit_cv(X_all[:, idx], y)
dep = dict(model=best, features=fs, mu=m["mu"].tolist(), sd=m["sd"].tolist(), w=m["w"].tolist(), b=float(m["b"]), lam=m["lam"],
           train_videos=vids, clip=[50, 100],
           note="monotone ridge (non-negative weights on standardized features), fitted on all 28 unique routines; "
                "the reported accuracy is the leave-one-out estimate")
dep_train = fit_cv(X_all[train_idx][:, idx], y[train_idx])
dep["train_only"] = dict(mu=dep_train["mu"].tolist(), sd=dep_train["sd"].tolist(), w=dep_train["w"].tolist(), b=float(dep_train["b"]), lam=dep_train["lam"])
dep["loo_models"] = {}
for i, v in enumerate(vids):
    tr = np.arange(len(y)) != i; mm = fit_cv(X_all[tr][:, idx], y[tr])
    dep["loo_models"][v] = dict(mu=mm["mu"].tolist(), sd=mm["sd"].tolist(), w=mm["w"].tolist(), b=float(mm["b"]))
dep["loo_MAE"] = res["models"][best]["loo"]["MAE"]; dep["loo_within10"] = res["models"][best]["loo"]["within10"]
res["deployed"] = dep; res["videos"] = vids; res["teacher"] = y.tolist()
json.dump(res, open(f"{OUT}/calib_results.json", "w"), indent=1)
json.dump(dep, open(f"{OUT}/calibrator.json", "w"), indent=1)
print("deployed:", best, "lambda", m["lam"], dict(zip(fs, np.round(m["w"], 2))))
