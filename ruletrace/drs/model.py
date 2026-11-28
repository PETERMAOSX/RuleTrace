"""DRS model: smooth STL (log-sum-exp) -> partial credits sigmoid(rho/tau) -> 7 features -> non-negative weights.

Score(v) = b + sum_k softplus(a_k) * zscore(f_k(v; theta))
  f_arm, f_leg, f_other : mean over instances of sigmoid(rho~ / tau); rho~ uses per-signal scales
                          sigma_s = sigma_s0 * exp(kappa_s) and sharpness beta
  f_rhythm              : mean exp(-delta^2 / (2 sigma_r^2))
  f_steady, f_form, f_form_low : timing consistency and similarity to the exemplar (fixed transforms)
"""
from __future__ import annotations

import numpy as np
import torch

PART = {"arm": 0, "leg": 1}
OPS = {"approx": 0, "ge": 1, "le": 2}
NEG = -1e4
NAMES = ["arm", "leg", "other", "rhythm", "steady", "form", "form_low"]
NAMES_ZH = {"arm": "手臂规则（软达标）", "leg": "腿部规则（软达标）", "other": "其他规则", "rhythm": "踩拍准确度",
            "steady": "节奏稳定性", "form": "整体动作相似度", "form_low": "最差 20% 拍的相似度"}


def _iter_atoms(inst):
    for i in inst:
        for n in i["tree"]:
            if n[0] == "atom":
                yield n[1]
            else:
                for g in n[1]:
                    for x in g:
                        yield x[1] if x[0] == "atom" else x[1][0][0][1]


def graph_of(rec):
    """Flatten one routine's predicate trees into index tensors.
    Levels: atom -> group (AND) -> conjunct (OR over groups) -> instance (AND over conjuncts) -> F/G over frames."""
    inst = rec["inst"]
    F = max([len(a["x"]) for a in _iter_atoms(inst)] + [1])
    X, OK, SIG, OP, V, TOL, A2G, G2C, C2I, IPART, ITEMP = ([] for _ in range(11))
    g = c = 0
    for ii, it in enumerate(inst):
        for node in it["tree"]:
            for grp in ([[node]] if node[0] == "atom" else node[1]):
                for kind, a in grp:
                    if kind != "atom":            # nested any_of inside a group: use its first alternative (rare)
                        kind, a = a[0][0]
                    n = len(a["x"]); x = np.zeros(F, np.float32); ok = np.zeros(F, bool); x[:n] = a["x"]; ok[:n] = a["ok"]
                    X.append(x); OK.append(ok); SIG.append(a["sig"]); OP.append(OPS[a["op"]]); V.append(a["v"]); TOL.append(a["tol"]); A2G.append(g)
                G2C.append(c); g += 1
            C2I.append(ii); c += 1
        IPART.append(PART.get(it["part"], 2)); ITEMP.append(1 if it["temporal"] == "G" else 0)
    if not X:   # no measurable instance: one dummy, fully unobserved atom
        X, OK, SIG, OP, V, TOL, A2G, G2C, C2I, IPART, ITEMP = [np.zeros(1, np.float32)], [np.zeros(1, bool)], [0], [0], [0.0], [0.0], [0], [0], [0], [2], [0]
        g = c = 1; inst = [None]
    t = lambda a, dt=torch.float32: torch.tensor(np.array(a), dtype=dt)
    d = np.asarray(rec["delta"], np.float32); fc = np.asarray(rec["form_cost"], np.float32)
    if len(fc) == 0:
        fc = np.zeros(1, np.float32)
    if len(d) == 0:
        d = np.zeros(1, np.float32)
    return dict(X=t(X), OK=t(OK, torch.bool), SIG=t(SIG, torch.long), OP=t(OP, torch.long), V=t(V), TOL=t(TOL), A2G=t(A2G, torch.long),
                G2C=t(G2C, torch.long), C2I=t(C2I, torch.long), IPART=t(IPART, torch.long), ITEMP=t(ITEMP, torch.long),
                ng=g, nc=c, ni=len(inst), delta=torch.tensor(d),
                static=torch.tensor([np.exp(-np.std(d) / 0.1), 1 - fc.mean(), np.percentile(1 - fc, 20)], dtype=torch.float32))


def seg_lse(vals, idx, n, beta, mask):
    """Soft max over segments along dim 0 of (N, F) values; masked entries ignored. Returns (n, F) and validity."""
    vals = torch.where(mask, beta * vals, torch.full_like(vals, NEG))
    m = torch.full((n, vals.shape[1]), NEG).index_reduce(0, idx, vals, "amax", include_self=True)
    s = torch.zeros((n, vals.shape[1])).index_add(0, idx, torch.exp(vals - m[idx]) * mask)
    valid = torch.zeros((n, vals.shape[1])).index_add(0, idx, mask.float()) > 0
    return (m + torch.log(s.clamp_min(1e-30))) / beta, valid


def smooth_rho(g, scale0, kappa, beta):
    sig = scale0[g["SIG"]] * torch.exp(kappa[g["SIG"]])
    x, v, tol = g["X"], g["V"][:, None], g["TOL"][:, None]
    r = torch.where((g["OP"] == 0)[:, None], tol - (x - v).abs(), torch.where((g["OP"] == 1)[:, None], x - v, v - x)) / sig[:, None]
    ok = g["OK"]
    gmin, gok = seg_lse(-r, g["A2G"], g["ng"], beta, ok); gmin = -gmin                        # AND within group
    gok = gok & (torch.zeros_like(gok, dtype=torch.float).index_add(0, g["A2G"], (~ok).float()) == 0)
    cmax, cok = seg_lse(gmin, g["G2C"], g["nc"], beta, gok)                                  # OR over groups
    imin, iok = seg_lse(-cmax, g["C2I"], g["ni"], beta, cok); imin = -imin                    # AND over conjuncts
    iok = iok & (torch.zeros_like(iok, dtype=torch.float).index_add(0, g["C2I"], (~cok).float()) == 0)
    Fv = torch.logsumexp(beta * torch.where(iok, imin, torch.full_like(imin, NEG)), 1) / beta
    Gv = -torch.logsumexp(-beta * torch.where(iok, imin, torch.full_like(imin, -NEG)), 1) / beta
    return torch.where(g["ITEMP"] == 1, Gv, Fv), iok.any(1)


def features(g, scale0, kappa, log_beta, log_tau, log_sr, smooth=True):
    """The 7 DRS features of one routine graph (differentiable in the parameters)."""
    beta = torch.exp(log_beta) if smooth else torch.tensor(60.0)
    tau, sr = torch.exp(log_tau), torch.exp(log_sr)
    rho, has = smooth_rho(g, scale0, kappa, beta)
    u = torch.sigmoid(rho / tau)
    allm = u[has].mean() if has.any() else torch.tensor(0.5)
    parts = [u[(g["IPART"] == p) & has].mean() if ((g["IPART"] == p) & has).any() else allm for p in range(3)]
    rhythm = torch.exp(-0.5 * (g["delta"] / sr) ** 2).mean()
    return torch.cat([torch.stack(parts + [rhythm]), g["static"]])
