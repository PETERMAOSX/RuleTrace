"""Differentiable Rule Scoring (DRS): learn how a teacher weighs the compiled rules, end to end through a smooth STL.

Score(v) = b + sum_k softplus(a_k) * zscore(f_k(v; theta))
  f_arm, f_leg, f_other : mean over rule instances of sigmoid(rho~ / tau), rho~ = smooth STL robustness with
                           learned per-signal tolerance scales sigma_s = sigma_s0 * exp(kappa_s) and temperature beta
  f_rhythm              : mean exp(-delta^2 / (2 sigma_r^2)), sigma_r learned
  f_steady, f_form, f_form_low : timing consistency and similarity to the exemplar (fixed transforms)
Loss = Huber(score, teacher) + lambda_rank * RankNet pairwise loss + priors (kappa ~ N(0, 0.5^2), log tau, log sigma_r) + L2(a).
All transforms are monotone and the weights non-negative, so the score is non-decreasing in every atom's robustness.
Uncertainty: CV+ conformal intervals (Barber et al., 2021). Evaluation: fixed 20/8 split and leave-one-out.
Usage: python learn_diff.py learn/atoms.pkl learn
"""
import json, pickle, sys, time
import numpy as np
import torch
from scipy.stats import spearmanr

torch.set_num_threads(8)
D = pickle.load(open(sys.argv[1], "rb")); OUT = sys.argv[2]
EX = "R05"
VIDS = sorted(v for v in D["videos"] if v != EX)
Y = np.array([D["videos"][v]["teacher"] for v in VIDS], float)
NS = len(D["signals"]); SCALE0 = torch.tensor(D["scale"], dtype=torch.float32)
PART = {"arm": 0, "leg": 1}
OPS = {"approx": 0, "ge": 1, "le": 2}


# ------------------------------------------------------------------ flatten every video's rule trees into index tensors
def flatten(v):
    """levels: atom -> group (AND) -> conj (OR over groups) -> instance (AND over conjuncts) -> (F/G over frames)"""
    d = D["videos"][v]; F = max([len(a[1]["x"]) for i in d["inst"] for n in i["tree"] for a in ([n] if n[0] == "atom" else [x for g in n[1] for x in g])] + [1])
    X, OK, SIG, OP, V, TOL, A2G = [], [], [], [], [], [], []
    G2C, C2I, IPART, ITEMP = [], [], [], []
    g = c = 0
    for ii, inst in enumerate(d["inst"]):
        for node in inst["tree"]:
            groups = [[node]] if node[0] == "atom" else node[1]
            for grp in groups:
                for kind, a in grp:
                    if kind != "atom":            # nested any_of inside a group: flatten its first alternative (rare)
                        kind, a = a[0][0]
                    n = len(a["x"]); x = np.zeros(F, np.float32); ok = np.zeros(F, bool); x[:n] = a["x"]; ok[:n] = a["ok"]
                    X.append(x); OK.append(ok); SIG.append(a["sig"]); OP.append(OPS[a["op"]]); V.append(a["v"]); TOL.append(a["tol"]); A2G.append(g)
                G2C.append(c); g += 1
            C2I.append(ii); c += 1
        IPART.append(PART.get(inst["part"], 2)); ITEMP.append(1 if inst["temporal"] == "G" else 0)
    t = lambda a, dt=torch.float32: torch.tensor(np.array(a), dtype=dt)
    return dict(X=t(X), OK=t(OK, torch.bool), SIG=t(SIG, torch.long), OP=t(OP, torch.long), V=t(V), TOL=t(TOL), A2G=t(A2G, torch.long),
                G2C=t(G2C, torch.long), C2I=t(C2I, torch.long), IPART=t(IPART, torch.long), ITEMP=t(ITEMP, torch.long),
                ng=g, nc=c, ni=len(d["inst"]), delta=torch.tensor(d["delta"]), T=d["T"],
                form=float(1 - d["form_cost"].mean()), form_low=float(np.percentile(1 - d["form_cost"], 20)),
                steady=float(np.exp(-np.std(d["delta"]) / 0.1)))


def flatten_all():
    """concatenate all videos into one graph; returns tensors + instance->video index"""
    parts = [flatten(v) for v in VIDS]
    out = {k: [] for k in ("X", "OK", "SIG", "OP", "V", "TOL", "A2G", "G2C", "C2I", "IPART", "ITEMP", "IVID")}
    go = co = io = 0; F = max(p["X"].shape[1] for p in parts)
    for vi, p in enumerate(parts):
        pad = F - p["X"].shape[1]
        out["X"].append(torch.nn.functional.pad(p["X"], (0, pad))); out["OK"].append(torch.nn.functional.pad(p["OK"], (0, pad)))
        for k in ("SIG", "OP", "V", "TOL", "IPART", "ITEMP"):
            out[k].append(p[k])
        out["A2G"].append(p["A2G"] + go); out["G2C"].append(p["G2C"] + co); out["C2I"].append(p["C2I"] + io)
        out["IVID"].append(torch.full((p["ni"],), vi, dtype=torch.long))
        go += p["ng"]; co += p["nc"]; io += p["ni"]
    g = {k: torch.cat(v) for k, v in out.items()}
    g.update(ng=go, nc=co, ni=io, nv=len(VIDS))
    g["delta"] = [p["delta"] for p in parts]
    g["static"] = torch.tensor([[p["steady"], p["form"], p["form_low"]] for p in parts], dtype=torch.float32)
    return g


G = flatten_all()
VIDX = {v: i for i, v in enumerate(VIDS)}
DL = torch.nn.utils.rnn.pad_sequence(G["delta"], batch_first=True); DM = torch.nn.utils.rnn.pad_sequence([torch.ones(len(d)) for d in G["delta"]], batch_first=True)
NEG = -1e4


def seg_lse(vals, idx, n, beta, mask):
    """soft max over segments along dim 0 (values (N,F)); masked entries ignored. Returns (n,F) and validity."""
    vals = torch.where(mask, beta * vals, torch.full_like(vals, NEG))
    m = torch.full((n, vals.shape[1]), NEG).index_reduce(0, idx, vals, "amax", include_self=True)
    s = torch.zeros((n, vals.shape[1])).index_add(0, idx, torch.exp(vals - m[idx]) * mask)
    valid = torch.zeros((n, vals.shape[1])).index_add(0, idx, mask.float()) > 0
    return (m + torch.log(s.clamp_min(1e-30))) / beta, valid


def smooth_rho(f, kappa, beta):
    sig = SCALE0[f["SIG"]] * torch.exp(kappa[f["SIG"]])
    x, v, tol = f["X"], f["V"][:, None], f["TOL"][:, None]
    r = torch.where((f["OP"] == 0)[:, None], tol - (x - v).abs(), torch.where((f["OP"] == 1)[:, None], x - v, v - x)) / sig[:, None]
    ok = f["OK"]
    gmin, gok = seg_lse(-r, f["A2G"], f["ng"], beta, ok); gmin = -gmin                       # AND within group (soft min)
    gok = gok & (torch.zeros_like(gok, dtype=torch.float).index_add(0, f["A2G"], (~ok).float()) == 0)
    cmax, cok = seg_lse(gmin, f["G2C"], f["nc"], beta, gok)                                 # OR over groups (soft max)
    imin, iok = seg_lse(-cmax, f["C2I"], f["ni"], beta, cok); imin = -imin                   # AND over conjuncts
    iok = iok & (torch.zeros_like(iok, dtype=torch.float).index_add(0, f["C2I"], (~cok).float()) == 0)
    # temporal operator over frames: F = soft max, G = soft min (masked)
    Fv = torch.logsumexp(beta * torch.where(iok, imin, torch.full_like(imin, NEG)), 1) / beta
    Gv = -torch.logsumexp(-beta * torch.where(iok, imin, torch.full_like(imin, -NEG)), 1) / beta
    rho = torch.where(f["ITEMP"] == 1, Gv, Fv)
    has = iok.any(1)
    return rho, has


class DRS(torch.nn.Module):
    NF = 7

    def __init__(self, learn_scales=True, smooth=True, credit=False):
        super().__init__()
        self.kappa = torch.nn.Parameter(torch.zeros(NS), requires_grad=learn_scales)
        self.log_tau = torch.nn.Parameter(torch.tensor(np.log(0.5), dtype=torch.float32))
        # learned monotone credit curve c(rho) = sum_k softplus(g_k) sigmoid((rho - t_k)/0.5) / sum_k softplus(g_k)  (lattice-style calibrator)
        self.credit = credit; self.knots = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
        self.g = torch.nn.Parameter(torch.zeros(3, 6), requires_grad=credit)
        self.log_sr = torch.nn.Parameter(torch.tensor(np.log(0.2), dtype=torch.float32))
        self.log_beta = torch.nn.Parameter(torch.tensor(np.log(4.0), dtype=torch.float32), requires_grad=smooth)
        self.a = torch.nn.Parameter(torch.zeros(self.NF))
        self.b = torch.nn.Parameter(torch.tensor(80.0))
        self.smooth = smooth
        self.mu = self.sd = None

    def feats(self, vs):
        beta = torch.exp(self.log_beta) if self.smooth else torch.tensor(60.0)
        tau = torch.exp(self.log_tau); sr = torch.exp(self.log_sr)
        rho, has = smooth_rho(G, self.kappa, beta)
        if self.credit:
            wk = torch.nn.functional.softplus(self.g)[G["IPART"]]                       # per body part curve
            u = (wk * torch.sigmoid((rho[:, None] - self.knots[None]) / 0.5)).sum(1) / wk.sum(1) * has
        else:
            u = torch.sigmoid(rho / tau) * has
        key = G["IVID"] * 3 + G["IPART"]
        num = torch.zeros(G["nv"] * 3).index_add(0, key, u); den = torch.zeros(G["nv"] * 3).index_add(0, key, has.float())
        allm = (torch.zeros(G["nv"]).index_add(0, G["IVID"], u) / torch.zeros(G["nv"]).index_add(0, G["IVID"], has.float()).clamp_min(1))
        pm = torch.where(den > 0, num / den.clamp_min(1), allm.repeat_interleave(3)).reshape(G["nv"], 3)
        rhythm = (torch.exp(-0.5 * (DL / sr) ** 2) * DM).sum(1) / DM.sum(1)
        allf = torch.cat([pm, rhythm[:, None], G["static"]], 1)
        return allf[[VIDX[v] for v in vs]]

    def forward(self, vs):
        Fz = self.feats(vs)
        z = (Fz - self.mu) / self.sd
        return self.b + z @ torch.nn.functional.softplus(self.a)


def fit(train, lam_rank=1.0, lam_prior=0.5, lam_w=0.01, iters=350, seed=0, **kw):
    torch.manual_seed(seed)
    m = DRS(**kw); y = torch.tensor([D["videos"][v]["teacher"] for v in train], dtype=torch.float32)
    with torch.no_grad():
        F0 = m.feats(train); m.mu, m.sd = F0.mean(0), F0.std(0) + 1e-4
        m.b.fill_(float(y.mean()))
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.03)
    dy = (y[:, None] - y[None, :]); P = (dy > 0).float()
    for it in range(iters):
        opt.zero_grad()
        F = m.feats(train)
        if it % 50 == 0:                                           # refresh standardization as theta moves
            with torch.no_grad():
                m.mu, m.sd = F.mean(0).detach(), F.std(0).detach() + 1e-4
        s = m.b + ((F - m.mu) / m.sd) @ torch.nn.functional.softplus(m.a)
        loss = torch.nn.functional.huber_loss(s, y, delta=5.0)
        if lam_rank:
            ds = s[:, None] - s[None, :]
            loss = loss + lam_rank * (torch.nn.functional.softplus(-ds / 2.0) * P).sum() / P.sum()
        loss = loss + lam_prior * ((m.kappa / 0.5) ** 2).sum() / NS + lam_prior * (m.log_tau - np.log(0.5)) ** 2 \
            + lam_prior * (m.log_sr - np.log(0.2)) ** 2 + lam_w * (m.a ** 2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        F = m.feats(train); m.mu, m.sd = F.mean(0), F.std(0) + 1e-4
        # final closed-form refit of intercept for calibration
        s = m.b + ((F - m.mu) / m.sd) @ torch.nn.functional.softplus(m.a); m.b += float((y - s).mean())
    return m


def ens_fit(train, n=3, **kw):
    return [fit(train, seed=s, **kw) for s in range(n)]


def ens_pred(ms, vs):
    with torch.no_grad():
        return np.clip(np.mean([m(vs).numpy() for m in ms], 0), 50, 100)


def metrics(yt, yp):
    e = yp - yt
    return dict(MAE=float(np.mean(abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))), rho=float(spearmanr(yt, yp)[0]),
                within5=float(np.mean(abs(e) <= 5)), within10=float(np.mean(abs(e) <= 10)))


def evaluate(name, **kw):
    t0 = time.time(); r = {}
    order = np.argsort(Y + np.arange(len(Y)) * 1e-3); te = np.sort(order[[1, 5, 8, 12, 15, 19, 22, 26]])
    tr = np.setdiff1d(np.arange(len(Y)), te)
    ms = ens_fit([VIDS[i] for i in tr], **kw); yp = ens_pred(ms, [VIDS[i] for i in te])
    r["fixed"] = metrics(Y[te], yp); r["fixed_pred"] = dict(zip([VIDS[i] for i in te], yp.tolist()))
    loo = np.zeros(len(Y))
    for i in range(len(Y)):
        ms = ens_fit([v for j, v in enumerate(VIDS) if j != i], **kw); loo[i] = ens_pred(ms, [VIDS[i]])[0]
    r["loo"] = metrics(Y, loo); r["loo_pred"] = dict(zip(VIDS, loo.tolist())); r["sec"] = round(time.time() - t0)
    print(f"{name:40s} fixed MAE {r['fixed']['MAE']:5.2f}  LOO MAE {r['loo']['MAE']:5.2f} RMSE {r['loo']['RMSE']:5.2f} "
          f"rho {r['loo']['rho']:.2f} ±5 {r['loo']['within5']*100:3.0f}% ±10 {r['loo']['within10']*100:3.0f}%  ({r['sec']}s)", flush=True)
    return r


def cv_plus(alpha=0.2, K=7, **kw):
    """CV+ prediction intervals (Barber et al. 2021) evaluated by leave-one-out: coverage and width."""
    cover, width, rows = [], [], []
    for i in range(len(Y)):
        idx = [j for j in range(len(Y)) if j != i]; rng = np.random.default_rng(i); perm = rng.permutation(idx)
        folds = np.array_split(perm, K); lo, hi = [], []
        for fo in folds:
            trn = [VIDS[j] for j in idx if j not in set(fo)]; ms = ens_fit(trn, n=1, **kw)
            pf = ens_pred(ms, [VIDS[j] for j in fo]); pi = ens_pred(ms, [VIDS[i]])[0]
            for j, p in zip(fo, pf):
                Rj = abs(Y[j] - p); lo.append(pi - Rj); hi.append(pi + Rj)
        n = len(lo); L = np.sort(lo)[max(int(np.floor(alpha * (n + 1))) - 1, 0)]; U = np.sort(hi)[min(int(np.ceil((1 - alpha) * (n + 1))) - 1, n - 1)]
        cover.append(L <= Y[i] <= U); width.append(U - L); rows.append((VIDS[i], Y[i], L, U))
    print(f"CV+ {int((1-alpha)*100)}% intervals: coverage {np.mean(cover)*100:.0f}% (guarantee >= {100*(1-2*alpha):.0f}%), mean width {np.mean(width):.1f}", flush=True)
    return dict(alpha=alpha, coverage=float(np.mean(cover)), width=float(np.mean(width)), rows=[list(map(lambda z: z if isinstance(z, str) else float(z), r)) for r in rows])


if __name__ == "__main__":
    res = {}
    if len(sys.argv) > 3 and sys.argv[3] == "v2":
        res = json.load(open(f"{OUT}/drs_results.json"))
        res["DRS-v2 (fixed tol., learned credit)"] = evaluate("DRS-v2 (fixed tol., learned credit)", learn_scales=False, credit=True)
        res["DRS-v2 w/o ranking"] = evaluate("DRS-v2 w/o ranking", learn_scales=False, credit=True, lam_rank=0.0)
        res["DRS-v2 w/o credit curve"] = res["DRS w/o learned tolerances"]
        res["cvplus_v2"] = cv_plus(learn_scales=False, credit=True)
        final = ens_fit(VIDS, n=5, learn_scales=False, credit=True)
        with torch.no_grad():
            res["learned_v2"] = dict(credit={p: torch.nn.functional.softplus(final[0].g[i]).tolist() for p, i in PART.items()},
                                     sigma_rhythm=float(torch.exp(final[0].log_sr)), beta=float(torch.exp(final[0].log_beta)),
                                     weights=dict(zip(["arm", "leg", "other", "rhythm", "steady", "form", "form_low"], torch.nn.functional.softplus(final[0].a).tolist())))
        print(json.dumps(res["learned_v2"], indent=1))
        json.dump(res, open(f"{OUT}/drs_results.json", "w"), indent=1)
        torch.save([dict(state={k: v.detach() for k, v in mm.state_dict().items()}, mu=mm.mu, sd=mm.sd) for mm in final], f"{OUT}/drs_v2_final.pt")
        sys.exit(0)
    res["DRS (full)"] = evaluate("DRS (full)")
    res["DRS w/o ranking loss"] = evaluate("DRS w/o ranking loss", lam_rank=0.0)
    res["DRS w/o learned tolerances"] = evaluate("DRS w/o learned tolerances", learn_scales=False)
    res["DRS w/o smooth STL (hard)"] = evaluate("DRS w/o smooth STL (hard)", smooth=False)
    res["cvplus"] = cv_plus()
    final = ens_fit(VIDS, n=5)
    with torch.no_grad():
        m = final[0]
        res["learned"] = dict(scales={s: float(D["scale"][k] * np.exp(m.kappa[k].item())) for k, s in enumerate(D["signals"])},
                              tau=float(torch.exp(m.log_tau)), sigma_rhythm=float(torch.exp(m.log_sr)), beta=float(torch.exp(m.log_beta)),
                              weights=dict(zip(["arm", "leg", "other", "rhythm", "steady", "form", "form_low"],
                                               torch.nn.functional.softplus(m.a).tolist())))
    print(json.dumps(res["learned"], indent=1))
    json.dump(res, open(f"{OUT}/drs_results.json", "w"), indent=1)
    torch.save([dict(state={k: v.detach() for k, v in mm.state_dict().items()}, mu=mm.mu, sd=mm.sd) for mm in final], f"{OUT}/drs_final.pt")
