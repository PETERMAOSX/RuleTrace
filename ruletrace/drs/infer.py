"""Score one routine with a deployed DRS ensemble, with a jackknife+ prediction interval (Barber et al., 2021)."""
from __future__ import annotations

import numpy as np
import torch

from .model import NAMES, NAMES_ZH, features, graph_of


def _feat(g, P, scale0):
    with torch.no_grad():
        return features(g, torch.tensor(scale0, dtype=torch.float32), torch.tensor(P["kappa"], dtype=torch.float32),
                        torch.tensor(P["log_beta"]), torch.tensor(P["log_tau"]), torch.tensor(P["log_sr"])).tolist()


def predict(ens, fs, clip=(50, 100)):
    """Mean prediction of an ensemble, mean per-feature contributions and mean intercept."""
    preds, contribs = [], []
    for P, f in zip(ens, fs):
        z = (np.array(f) - np.array(P["mu"])) / np.array(P["sd"]); w = np.log1p(np.exp(np.array(P["a"])))
        c = w * z; preds.append(P["b"] + c.sum()); contribs.append(c)
    return float(np.clip(np.mean(preds), *clip)), np.mean(contribs, 0).tolist(), float(np.mean([P["b"] for P in ens]))


def residuals(dep):
    if "loo_residual" in dep:
        return dep["loo_residual"]
    return {v: abs(dep["teacher"][v] - dep["loo_pred"][v]) for v in dep["loo"]}


def jackknife_plus(dep, f_of, alpha=0.2, clip=(50, 100)):
    """Interval from the stored leave-one-out ensembles; coverage >= 1 - 2 alpha."""
    R = residuals(dep); lo, hi = [], []
    for v, ens in dep["loo"].items():
        p, _, _ = predict(ens, [f_of(P) for P in ens], clip)
        lo.append(p - R[v]); hi.append(p + R[v])
    n = len(lo); lo, hi = np.sort(lo), np.sort(hi)
    return float(lo[max(int(np.floor(alpha * (n + 1))) - 1, 0)]), float(hi[min(int(np.ceil((1 - alpha) * (n + 1))) - 1, n - 1)])


def score_routine(dep, rec):
    """rec: drs.atoms.routine_record(...). Returns teacher-scale prediction, interval and feature contributions."""
    g = graph_of(rec)
    clip = tuple(dep.get("clip", (50, 100)))
    ens = dep["full"]
    fs = [_feat(g, P, dep["scale0"]) for P in ens]
    pred, contrib, base = predict(ens, fs, clip)
    lo, hi = jackknife_plus(dep, lambda P: _feat(g, P, dep["scale0"]), clip=clip)
    f = np.mean(fs, 0); P0 = ens[0]
    return dict(teacher_pred=pred, teacher_lo=max(lo, clip[0]), teacher_hi=min(hi, clip[1]),
                calib=dict(method="DRS", base=base, loo_MAE=dep["loo_MAE"], coverage=dep["cvplus"]["coverage"],
                           n_train=len(dep["loo"]),
                           learned=dict(beta=float(np.exp(P0["log_beta"])), tau=float(np.exp(P0["log_tau"])), sigma_r=float(np.exp(P0["log_sr"]))),
                           contributions=[dict(name=k, zh=NAMES_ZH[k], value=float(v), contrib=float(c))
                                          for k, v, c in zip(NAMES, f, contrib)]))
