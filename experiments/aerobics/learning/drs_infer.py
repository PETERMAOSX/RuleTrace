"""DRS inference for one routine (used by the demo) + training of the deployed ensembles (run as a script).

Deployed configuration (chosen by the leave-one-out study): tolerances fixed to the compiled rules, smooth STL with learned
temperature beta, learned partial-credit temperature tau and rhythm tolerance sigma_r, non-negative weights on 7 features."""
import json, sys
import numpy as np
import torch

PART = {"arm": 0, "leg": 1}
OPS = {"approx": 0, "ge": 1, "le": 2}
NEG = -1e4


def graph_of(inst, delta, form_cost):
    """flatten one routine's rule trees (same layout as learn_diff.flatten)"""
    atoms = [a for i in inst for n in i["tree"] for a in ([n] if n[0] == "atom" else [x for g in n[1] for x in g])]
    F = max([len(a[1]["x"]) for a in atoms] + [1])
    X, OK, SIG, OP, V, TOL, A2G, G2C, C2I, IPART, ITEMP = ([] for _ in range(11))
    g = c = 0
    for ii, it in enumerate(inst):
        for node in it["tree"]:
            for grp in ([[node]] if node[0] == "atom" else node[1]):
                for kind, a in grp:
                    if kind != "atom":
                        kind, a = a[0][0]
                    n = len(a["x"]); x = np.zeros(F, np.float32); ok = np.zeros(F, bool); x[:n] = a["x"]; ok[:n] = a["ok"]
                    X.append(x); OK.append(ok); SIG.append(a["sig"]); OP.append(OPS[a["op"]]); V.append(a["v"]); TOL.append(a["tol"]); A2G.append(g)
                G2C.append(c); g += 1
            C2I.append(ii); c += 1
        IPART.append(PART.get(it["part"], 2)); ITEMP.append(1 if it["temporal"] == "G" else 0)
    t = lambda a, dt=torch.float32: torch.tensor(np.array(a), dtype=dt)
    d = np.asarray(delta, np.float32); fc = np.asarray(form_cost, np.float32)
    return dict(X=t(X), OK=t(OK, torch.bool), SIG=t(SIG, torch.long), OP=t(OP, torch.long), V=t(V), TOL=t(TOL), A2G=t(A2G, torch.long),
                G2C=t(G2C, torch.long), C2I=t(C2I, torch.long), IPART=t(IPART, torch.long), ITEMP=t(ITEMP, torch.long),
                ng=g, nc=c, ni=len(inst), delta=torch.tensor(d),
                static=torch.tensor([np.exp(-np.std(d) / 0.1), 1 - fc.mean(), np.percentile(1 - fc, 20)], dtype=torch.float32))


def _seg(vals, idx, n, beta, mask):
    vals = torch.where(mask, beta * vals, torch.full_like(vals, NEG))
    m = torch.full((n, vals.shape[1]), NEG).index_reduce(0, idx, vals, "amax", include_self=True)
    s = torch.zeros((n, vals.shape[1])).index_add(0, idx, torch.exp(vals - m[idx]) * mask)
    return (m + torch.log(s.clamp_min(1e-30))) / beta, torch.zeros((n, vals.shape[1])).index_add(0, idx, mask.float()) > 0


def features(g, P, scale0):
    beta = float(np.exp(P["log_beta"])); tau = float(np.exp(P["log_tau"])); sr = float(np.exp(P["log_sr"]))
    sig = torch.tensor(scale0)[g["SIG"]] * torch.exp(torch.tensor(P["kappa"]))[g["SIG"]]
    x, v, tol = g["X"], g["V"][:, None], g["TOL"][:, None]
    r = torch.where((g["OP"] == 0)[:, None], tol - (x - v).abs(), torch.where((g["OP"] == 1)[:, None], x - v, v - x)) / sig[:, None]
    ok = g["OK"]
    gm, gok = _seg(-r, g["A2G"], g["ng"], beta, ok); gm = -gm
    gok = gok & (torch.zeros_like(gok, dtype=torch.float).index_add(0, g["A2G"], (~ok).float()) == 0)
    cm, cok = _seg(gm, g["G2C"], g["nc"], beta, gok)
    im, iok = _seg(-cm, g["C2I"], g["ni"], beta, cok); im = -im
    iok = iok & (torch.zeros_like(iok, dtype=torch.float).index_add(0, g["C2I"], (~cok).float()) == 0)
    Fv = torch.logsumexp(beta * torch.where(iok, im, torch.full_like(im, NEG)), 1) / beta
    Gv = -torch.logsumexp(-beta * torch.where(iok, im, torch.full_like(im, -NEG)), 1) / beta
    rho = torch.where(g["ITEMP"] == 1, Gv, Fv); has = iok.any(1)
    u = torch.sigmoid(rho / tau)
    allm = u[has].mean() if has.any() else torch.tensor(0.5)
    parts = [u[(g["IPART"] == p) & has].mean() if ((g["IPART"] == p) & has).any() else allm for p in range(3)]
    rhythm = torch.exp(-0.5 * (g["delta"] / sr) ** 2).mean()
    return torch.stack(parts + [rhythm]).tolist() + g["static"].tolist()


NAMES = ["arm", "leg", "other", "rhythm", "steady", "form", "form_low"]
ZH = {"arm": "手臂规则（软达标）", "leg": "腿部规则（软达标）", "other": "其他规则", "rhythm": "踩拍准确度", "steady": "节奏稳定性",
      "form": "整体动作相似度", "form_low": "最差 20% 拍的相似度"}


def predict(ens, fs):
    """ens: list of param dicts, fs: matching list of feature vectors; returns mean prediction, mean contributions, intercept"""
    preds, contribs = [], []
    for P, f in zip(ens, fs):
        z = (np.array(f) - np.array(P["mu"])) / np.array(P["sd"]); w = np.log1p(np.exp(np.array(P["a"])))
        c = w * z; preds.append(P["b"] + c.sum()); contribs.append(c)
    return float(np.clip(np.mean(preds), 50, 100)), np.mean(contribs, 0).tolist(), float(np.mean([P["b"] for P in ens]))


if __name__ == "__main__":                     # train deployed + leave-one-out ensembles, CV+ for the chosen config
    sys.argv = [sys.argv[0], "learn/atoms.pkl", "learn"]
    src = open("learn_diff.py").read().split('if __name__ == "__main__":')[0]
    exec(src)
    KW = dict(learn_scales=False)
    def dump(m):
        return dict(kappa=m.kappa.detach().tolist(), log_tau=float(m.log_tau), log_sr=float(m.log_sr), log_beta=float(m.log_beta),
                    a=m.a.detach().tolist(), b=float(m.b), mu=m.mu.tolist(), sd=m.sd.tolist())
    res = json.load(open("learn/drs_results.json"))
    res["cvplus_deployed"] = cv_plus(**KW)
    full = [dump(m) for m in ens_fit(VIDS, n=5, **KW)]
    loo, loo_pred = {}, {}
    for i, v in enumerate(VIDS):
        ms = ens_fit([u for u in VIDS if u != v], n=3, **KW)
        loo[v] = [dump(m) for m in ms]; loo_pred[v] = float(ens_pred(ms, [v])[0])
        print("loo", v, Y[i], round(loo_pred[v], 1), flush=True)
    dep = dict(config="DRS, fixed tolerances (learned: beta, tau, sigma_r, 7 non-negative weights)", names=NAMES, scale0=D["scale"],
               full=full, loo=loo, loo_pred=loo_pred, teacher={v: float(y) for v, y in zip(VIDS, Y)}, loo_MAE=res["DRS w/o learned tolerances"]["loo"]["MAE"],
               cvplus=dict(coverage=res["cvplus_deployed"]["coverage"], width=res["cvplus_deployed"]["width"]))
    json.dump(dep, open("learn/drs_deploy.json", "w"))
    json.dump(res, open("learn/drs_results.json", "w"), indent=1)
    P = full[0]
    print("learned: beta", np.exp(P["log_beta"]), "tau", np.exp(P["log_tau"]), "sigma_r", np.exp(P["log_sr"]),
          "weights", dict(zip(NAMES, np.round(np.log1p(np.exp(np.array(P["a"]))), 2))))


def jackknife_plus(dep, f_of, exclude=None, alpha=0.2):
    """jackknife+ interval (Barber et al. 2021) from the stored leave-one-out ensembles.
    f_of(P) -> feature vector of the query routine under parameters P. Coverage >= 1-2*alpha."""
    lo, hi = [], []
    for v, ens in dep["loo"].items():
        if v == exclude:
            continue
        p, _, _ = predict(ens, [f_of(P) for P in ens])
        R = abs(dep["teacher"][v] - dep["loo_pred"][v]); lo.append(p - R); hi.append(p + R)
    n = len(lo); lo, hi = np.sort(lo), np.sort(hi)
    return float(lo[max(int(np.floor(alpha * (n + 1))) - 1, 0)]), float(hi[min(int(np.ceil((1 - alpha) * (n + 1))) - 1, n - 1)])


def inst_of(sg, R, STL, counts):
    """same extraction as dump_atoms.py, for one routine"""
    import s5_stl as S5
    SIGS = list(S5.SCALE)

    def atom_raw(p, m):
        x, ok = sg.signal(p["signal"], p["args"])
        return dict(sig=SIGS.index(p["signal"]), op=p["op"], v=float(p["value"]), tol=float(p.get("tol") or 0.0),
                    x=np.asarray(x[m], np.float32), ok=np.asarray(ok[m], bool))

    def tree(preds, m):
        return [("or", [tree(g, m) for g in p["any_of"]]) if "any_of" in p else ("atom", atom_raw(p, m)) for p in preds]
    win = {c["count"]: c for c in counts}; out = []
    for r, e in zip(R, STL):
        if e["verdict"] not in ("T", "F") or not r["predicates"]:
            continue
        c = win[r["count"]]; T = c["end"] - c["start"]
        m = (sg.t >= c["beat_time"] - 0.5 * T) & (sg.t < c["beat_time"] + 0.5 * T)
        out.append(dict(part=r["part"], temporal=r["temporal"], tree=tree(r["predicates"], m)))
    return out


def score_routine(dep, sg, R, STL, counts, form_c, name=""):
    inst = inst_of(sg, R, STL, counts)
    delta = [c["delta"] for c in counts if c["status"] != "out_of_video"]
    fc = [x for x in form_c if x is not None and not np.isnan(x)] or [0.0]
    g = graph_of(inst, delta, fc)
    key = next((v for v in dep["loo"] if v in name), None)
    ens = dep["loo"][key] if key else dep["full"]
    fs = [features(g, P, dep["scale0"]) for P in ens]
    pred, contrib, base = predict(ens, fs)
    lo, hi = jackknife_plus(dep, lambda P: features(g, P, dep["scale0"]), exclude=key)
    f = np.mean(fs, 0)
    P0 = ens[0]
    return dict(teacher_pred=pred, teacher_lo=max(lo, 50.0), teacher_hi=min(hi, 100.0),
                calib=dict(method="DRS", in_training=bool(key), held_out_video=key, base=base, loo_MAE=dep["loo_MAE"],
                           coverage=dep["cvplus"]["coverage"], learned=dict(beta=float(np.exp(P0["log_beta"])), tau=float(np.exp(P0["log_tau"])),
                                                                          sigma_r=float(np.exp(P0["log_sr"]))),
                           contributions=[dict(name=k, zh=ZH[k], value=float(v), contrib=float(c)) for k, v, c in zip(NAMES, f, contrib)]))
