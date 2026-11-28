"""Baselines for score calibration on the 15 interpretable features: monotone ridge (previous), kernel ridge,
Gaussian process with ARD kernel, random forest, gradient boosting, small MLP. Same fixed split + leave-one-out."""
import json, sys, warnings
import numpy as np
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
warnings.filterwarnings("ignore")
F = json.load(open(sys.argv[1])); vids = sorted(F); y = np.array([F[v]["teacher"] for v in vids], float)
names = list(next(iter(F.values()))["features"]); X = np.array([[F[v]["features"][k] for k in names] for v in vids])
MODELS = {
    "Ridge (all features)": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "Kernel ridge (RBF)": lambda: make_pipeline(StandardScaler(), KernelRidge(kernel="rbf", alpha=1.0, gamma=0.05)),
    "Gaussian process (ARD)": lambda: make_pipeline(StandardScaler(), GaussianProcessRegressor(
        C(100.0) * RBF(length_scale=np.ones(len(names)) * 3.0, length_scale_bounds=(0.1, 100)) + WhiteKernel(10.0), normalize_y=True, n_restarts_optimizer=2, random_state=0)),
    "Random forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0),
    "Gradient boosting": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0),
    "MLP (2x16)": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 16), alpha=1.0, max_iter=4000, random_state=0)),
}
def met(yt, yp):
    e = yp - yt
    return dict(MAE=float(np.mean(abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))), rho=float(spearmanr(yt, yp)[0]),
                within5=float(np.mean(abs(e) <= 5)), within10=float(np.mean(abs(e) <= 10)))
order = np.argsort(y + np.arange(len(y)) * 1e-3); te = np.sort(order[[1, 5, 8, 12, 15, 19, 22, 26]]); tr = np.setdiff1d(np.arange(len(y)), te)
res = {}
for n, mk in MODELS.items():
    m = mk().fit(X[tr], y[tr]); fx = met(y[te], np.clip(m.predict(X[te]), 50, 100))
    loo = np.array([np.clip(mk().fit(X[np.arange(len(y)) != i], y[np.arange(len(y)) != i]).predict(X[i:i + 1])[0], 50, 100) for i in range(len(y))])
    res[n] = dict(fixed=fx, loo=met(y, loo), loo_pred=dict(zip(vids, loo.tolist())))
    r = res[n]["loo"]; print(f"{n:28s} fixed MAE {fx['MAE']:5.2f}  LOO MAE {r['MAE']:5.2f} RMSE {r['RMSE']:5.2f} rho {r['rho']:.2f} ±5 {r['within5']*100:3.0f}% ±10 {r['within10']*100:3.0f}%", flush=True)
json.dump(res, open(sys.argv[2] + "/baselines.json", "w"), indent=1)
