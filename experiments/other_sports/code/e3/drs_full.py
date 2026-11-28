"""Full Differentiable Rule Scoring (DRS) on any dataset dumped by drs_dump.py.
Same model as the aerobics DRS (learn_diff.py) without the music-specific terms:
  rho~  = smooth STL robustness (soft AND / OR / F / G with learned sharpness beta) with learned per-signal tolerance scales
  f_k   = mean over rule instances of part k of sigmoid(rho~ / tau)          (tau learned)
  score = b + sum_k softplus(a_k) * zscore(f_k)                               (non-negative weights -> monotone)
Loss: Huber + RankNet + log-normal priors on the tolerance scales, tau and beta; 3-seed ensemble; CV+ prediction intervals.
Where the official rules define the total from execution (diving: DD x execution; RG: D + E - penalty), the model predicts
execution and the total is composed by that rule.
Usage: python drs_full.py <config.json> <out.json> [--device cpu|cuda]"""
import gzip, json, sys, time
import numpy as np, torch
from scipy.stats import spearmanr
CFG = json.load(open(sys.argv[1])); OUT = sys.argv[2]
DEV = torch.device(sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu")
torch.set_num_threads(8); NEG = -1e4

# ------------------------------------------------------------------ data: videos with labels, rule instances with atoms
def load():
    vids, insts = [], []
    for part in CFG["parts"]:                     # each part: one dump + the evaluator output whose key order matches
        D = json.load(gzip.open(part["dump"], "rt")); EV = json.load(open(part["ev"])); keys = list(EV)
        assert len(keys) == D["n_videos"], (part["dump"], len(keys), D["n_videos"])
        off = len(vids)
        for k in keys:
            rec = {f: EV[k].get(f) for f in CFG["fields"]}; sp = part.get("split") or rec.pop("split", None)
            if CFG.get("test_ids") is not None: sp = "test" if k.split("__")[-1].lstrip("0") in CFG["test_ids"] or k in CFG["test_ids"] else "train"
            vids.append(dict(key=k, split=sp, **rec))
        for it in D["instances"]:
            it["vid"] += off; insts.append(it)
        kind, scale = D["kind"], D["scale"]
    return vids, insts, kind, scale
VIDS, INSTS, KIND, SCALE = load()
if CFG.get("filter"):                              # e.g. one AQA-7 sport
    f = CFG["filter"]; keep = [i for i, v in enumerate(VIDS) if str(v.get(f[0])) == f[1]]; remap = {o: n for n, o in enumerate(keep)}
    VIDS = [VIDS[i] for i in keep]; INSTS = [dict(it, vid=remap[it["vid"]]) for it in INSTS if it["vid"] in remap]
SPLITFN = CFG.get("split_rule")
for i, v in enumerate(VIDS):
    if SPLITFN == "first_n": v["split"] = "train" if i < CFG["n_train"] else "test"
    elif v["split"] is None: v["split"] = "test" if v.get(CFG.get("test_field", "test")) else "train"
if CFG.get("train_subset"):                       # few-shot: keep only the listed training videos (same draws as the TSA runs)
    import pickle; _keep = {"%s__%s" % (c, i) for c, i in pickle.load(open(CFG["train_subset"], "rb"))}
    for v in VIDS:
        if v["split"] == "train" and v["key"] not in _keep: v["split"] = "unused"
SIGS = sorted({a["sig"] for it in INSTS for g in it["groups"] for a in g}); SIDX = {s: i for i, s in enumerate(SIGS)}
SCALE0 = torch.tensor([SCALE[KIND[s]] for s in SIGS], dtype=torch.float32, device=DEV)
PARTS = CFG["groups"]; PNAMES = sorted(set(PARTS.values())); PIDX = {p: i for i, p in enumerate(PNAMES)}
NP = len(PNAMES)
INSTS = [it for it in INSTS if it["rule_id"] in PARTS and any(len(g) for g in it["groups"])]

def build():
    Fm = max(len(a["x"]) for it in INSTS for g in it["groups"] for a in g)
    X, OK, SIG, OP, V, A2G, G2I, IV, IP, IT = [], [], [], [], [], [], [], [], [], []
    g = 0
    for ii, it in enumerate(INSTS):
        for grp in it["groups"]:
            for a in grp:
                n = len(a["x"]); x = np.zeros(Fm, np.float32); ok = np.zeros(Fm, bool); x[:n] = a["x"]; ok[:n] = np.array(a["ok"], bool)
                X.append(x); OK.append(ok); SIG.append(SIDX[a["sig"]]); OP.append(1 if a["op"] == "ge" else 2); V.append(a["v"]); A2G.append(g)
            G2I.append(ii); g += 1
        IV.append(it["vid"]); IP.append(PIDX[PARTS[it["rule_id"]]]); IT.append(1 if it["temporal"] == "G" else 0)
    t = lambda a, dt=torch.float32: torch.tensor(np.array(a), dtype=dt, device=DEV)
    return dict(X=t(X), OK=t(OK, torch.bool), SIG=t(SIG, torch.long), OP=t(OP, torch.long), V=t(V), A2G=t(A2G, torch.long), G2I=t(G2I, torch.long),
                IV=t(IV, torch.long), IP=t(IP, torch.long), IT=t(IT, torch.long), ng=g, ni=len(INSTS), nv=len(VIDS))
G = build()
print(f"{CFG['name']}: {len(VIDS)} videos, {G['ni']} rule instances, {len(G['X'])} atoms, parts {PNAMES}", flush=True)

def seg_lse(vals, idx, n, beta, mask):
    vals = torch.where(mask, beta * vals, torch.full_like(vals, NEG))
    m = torch.full((n, vals.shape[1]), NEG, device=DEV).index_reduce(0, idx, vals, "amax", include_self=True)
    s = torch.zeros((n, vals.shape[1]), device=DEV).index_add(0, idx, torch.exp(vals - m[idx]) * mask)
    valid = torch.zeros((n, vals.shape[1]), device=DEV).index_add(0, idx, mask.float()) > 0
    return (m + torch.log(s.clamp_min(1e-30))) / beta, valid

def smooth_rho(kappa, beta):
    sig = SCALE0[G["SIG"]] * torch.exp(kappa[G["SIG"]])
    r = torch.where((G["OP"] == 1)[:, None], G["X"] - G["V"][:, None], G["V"][:, None] - G["X"]) / sig[:, None]
    ok = G["OK"]
    gmin, gok = seg_lse(-r, G["A2G"], G["ng"], beta, ok); gmin = -gmin                       # AND inside an alternative
    gok = gok & (torch.zeros_like(gok, dtype=torch.float).index_add(0, G["A2G"], (~ok).float()) == 0)
    imax, iok = seg_lse(gmin, G["G2I"], G["ni"], beta, gok)                                 # OR over alternatives
    Fv = torch.logsumexp(beta * torch.where(iok, imax, torch.full_like(imax, NEG)), 1) / beta
    Gv = -torch.logsumexp(-beta * torch.where(iok, imax, torch.full_like(imax, -NEG)), 1) / beta
    return torch.where(G["IT"] == 1, Gv, Fv), iok.any(1)

class DRS(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.kappa = torch.nn.Parameter(torch.zeros(len(SIGS), device=DEV)); s.log_tau = torch.nn.Parameter(torch.tensor(np.log(0.5), dtype=torch.float32, device=DEV))
        s.log_beta = torch.nn.Parameter(torch.tensor(np.log(4.0), dtype=torch.float32, device=DEV)); s.a = torch.nn.Parameter(torch.zeros(NP, device=DEV))
        s.b = torch.nn.Parameter(torch.tensor(0.0, device=DEV)); s.mu = s.sd = None
    def feats(s):
        rho, has = smooth_rho(s.kappa, torch.exp(s.log_beta)); u = torch.sigmoid(rho / torch.exp(s.log_tau)) * has
        key = G["IV"] * NP + G["IP"]
        num = torch.zeros(G["nv"] * NP, device=DEV).index_add(0, key, u); den = torch.zeros(G["nv"] * NP, device=DEV).index_add(0, key, has.float())
        allm = torch.zeros(G["nv"], device=DEV).index_add(0, G["IV"], u) / torch.zeros(G["nv"], device=DEV).index_add(0, G["IV"], has.float()).clamp_min(1)
        return torch.where(den > 0, num / den.clamp_min(1), allm.repeat_interleave(NP)).reshape(G["nv"], NP)
    def score(s, F): return s.b + ((F - s.mu) / s.sd) @ torch.nn.functional.softplus(s.a)

Y = np.array([v[CFG["target"]] for v in VIDS], float)
def fit(tr, seed=0, iters=300, lam_rank=1.0, lam_prior=0.5, lam_w=0.01):
    torch.manual_seed(seed); m = DRS(); tri = torch.tensor(tr, device=DEV)
    ym, ys = Y[tr].mean(), Y[tr].std() + 1e-9; y = torch.tensor((Y[tr] - ym) / ys, dtype=torch.float32, device=DEV)
    opt = torch.optim.Adam(m.parameters(), lr=0.03); P = (y[:, None] - y[None, :] > 0).float()
    for it in range(iters):
        opt.zero_grad(); F = m.feats()[tri]
        if it % 50 == 0:
            with torch.no_grad(): m.mu, m.sd = F.mean(0).detach(), F.std(0).detach() + 1e-4
        s = m.score(F); loss = torch.nn.functional.huber_loss(s, y, delta=1.0)
        if lam_rank: ds = s[:, None] - s[None, :]; loss = loss + lam_rank * (torch.nn.functional.softplus(-ds / 0.5) * P).sum() / P.sum().clamp_min(1)
        loss = loss + lam_prior * ((m.kappa / 0.5) ** 2).mean() + lam_prior * (m.log_tau - np.log(0.5)) ** 2 + lam_prior * 0.25 * (m.log_beta - np.log(4.0)) ** 2 + lam_w * (m.a ** 2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        F = m.feats()[tri]; m.mu, m.sd = F.mean(0), F.std(0) + 1e-4; m.b += float((y - m.score(F)).mean())
    m.ym, m.ys = ym, ys; return m
def predict(ms, idx):
    with torch.no_grad(): return np.mean([(m.score(m.feats()[torch.tensor(idx, device=DEV)]).cpu().numpy() * m.ys + m.ym) for m in ms], 0)
def compose(pred, idx):                            # total score from execution by the official rule, if defined
    c = CFG.get("compose")
    if c == "dd_x": return pred * np.array([VIDS[i]["dd"] for i in idx])
    if c == "d_plus_e_minus_pen": return np.array([VIDS[i]["D"] - VIDS[i]["pen"] for i in idx]) + pred
    return None

tr = [i for i, v in enumerate(VIDS) if v["split"] == "train"]; te = [i for i, v in enumerate(VIDS) if v["split"] == "test"]
t0 = time.time(); ens = [fit(tr, seed=s) for s in range(3)]; p = predict(ens, te)
rng = np.random.default_rng(0)
def ci(a, b): bs = [spearmanr(a[i], b[i])[0] for i in (rng.integers(0, len(a), len(a)) for _ in range(1000))]; return [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
res = dict(name=CFG["name"], n_train=len(tr), n_test=len(te), target=CFG["target"],
           test=dict(rho=float(spearmanr(Y[te], p)[0]), ci=ci(Y[te], p), mae=float(np.mean(abs(p - Y[te]))), mae_const=float(np.mean(abs(Y[tr].mean() - Y[te])))))
# zero-shot reference: same smooth evaluator at its prior (equal weights, document thresholds)
with torch.no_grad():
    m0 = DRS(); F0 = m0.feats().cpu().numpy(); zs = np.nanmean(F0, 1)
res["zero_shot_test_rho"] = float(spearmanr(Y[te], zs[te])[0])
tot = compose(p, te)
if tot is not None:
    yt = np.array([VIDS[i][CFG["total_field"]] for i in te]); res["total"] = dict(rho=float(spearmanr(yt, tot)[0]), ci=ci(yt, tot), field=CFG["total_field"], rule=CFG["compose"])
    res["total"]["zero_shot_rho"] = float(spearmanr(yt, compose(zs[te] * Y[tr].std() / (zs[tr].std() + 1e-9), te))[0])
# CV+ 80% intervals for the test videos (K folds of the training set)
K = CFG.get("cv_folds", 5); folds = np.array_split(np.random.default_rng(1).permutation(tr), K); lo, hi = [], []
for fo in folds:
    trk = [i for i in tr if i not in set(fo)]; mk = [fit(trk, seed=0, iters=200)]; R = np.abs(Y[fo] - predict(mk, list(fo))); pt = predict(mk, te)
    lo.append(pt[None, :] - R[:, None]); hi.append(pt[None, :] + R[:, None])
lo, hi = np.concatenate(lo, 0), np.concatenate(hi, 0); a = 0.2; n = lo.shape[0]
L = np.sort(lo, 0)[max(int(np.floor(a * (n + 1))) - 1, 0)]; U = np.sort(hi, 0)[min(int(np.ceil((1 - a) * (n + 1))) - 1, n - 1)]
res["cvplus80"] = dict(coverage=float(np.mean((Y[te] >= L) & (Y[te] <= U))), width=float(np.mean(U - L)))
with torch.no_grad():
    res["learned"] = dict(tau=float(torch.exp(ens[0].log_tau)), beta=float(torch.exp(ens[0].log_beta)), weights=dict(zip(PNAMES, torch.nn.functional.softplus(ens[0].a).tolist())),
                          tolerance_scale={s: float(SCALE0[i] * torch.exp(ens[0].kappa[i])) for i, s in enumerate(SIGS)})
res["seconds"] = round(time.time() - t0); print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
