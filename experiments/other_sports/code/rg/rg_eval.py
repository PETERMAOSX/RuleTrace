"""Rule evaluation on the RG (rhythmic gymnastics) dataset: whole routines, pose-derived windows (split shapes, balances).
Label: execution score (E, out of 10) from train.txt / test.txt.
Usage: python rg_eval.py <rg dir> <pose dir> <rules.json> <out.json> [--stride 5]"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FD_ROOT", os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/finediving/"))
import dive_eval as E
ROOT, PD, RF, OUT = sys.argv[1:5]; STRIDE = int(sys.argv[sys.argv.index("--stride") + 1]) if "--stride" in sys.argv else 5
FPS = 25.0 / STRIDE
E.SIGKIND.update(leg_split="angle", balance_hold_s="ratio", thigh_elev_max="angle")
E.SCALE.setdefault("ratio", 0.15)
PH = {"全套": "routine", "劈腿形": "split", "平衡": "balance"}


class SigRG(E.Sig):
    def get(self, name):
        K = self.K
        if name == "leg_split":
            u, w = K[:, 13] - K[:, 11], K[:, 14] - K[:, 12]
            c = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-8)
            return np.degrees(np.arccos(np.clip(c, -1, 1))), self.ok(11, 12, 13, 14)
        if name == "thigh_elev_max":
            out = []
            for h, k in ((11, 13), (12, 14)):
                v = K[:, k] - K[:, h]; out.append(np.degrees(np.arcsin(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))))
            return np.fmax(*out), self.ok(11, 13) | self.ok(12, 14)
        if name == "balance_hold_s":
            m = self.balance_mask(); run = np.zeros(len(m)); c = 0
            for i, x in enumerate(m):
                c = c + 1 if x else 0; run[i] = c / FPS
            return run, m
        return super().get(name)

    def balance_mask(self):
        K = self.K; te, ot = self.get("thigh_elev_max")
        dy = np.abs(K[:, 15, 1] - K[:, 16, 1]) / self.torso; oa = self.ok(15, 16)
        return ot & oa & (te >= 0) & (dy >= 0.8)


def labels():
    L = {}
    for split in ("train", "test"):
        for l in open(f"{ROOT}/{split}.txt"):
            p = l.split()
            if len(p) >= 5 and p[0][0].isalpha() and p[0] != "Video_Name":
                L[p[0]] = dict(split=split, D=float(p[1]), E=float(p[2]), total=float(p[3]), pen=float(p[4]))
    return L


def norm_rules(R):
    items = R["rules"] if "rules" in R else R["items"]; out = []
    for it in items:
        ps = [p for p in it.get("predicates") or [] if isinstance(p, dict) and p.get("signal") in E.SIGKIND and p.get("op") in ("ge", "le") and isinstance(p.get("value"), (int, float))]
        ph = PH.get(it.get("phase"), it.get("phase"))
        out.append(dict(rule_id=str(it.get("rule_id")), phase=ph if ph in ("routine", "split", "balance") else "routine", temporal=it.get("temporal") if it.get("temporal") in ("F", "G") else "F", predicates=ps))
    return out


RU = norm_rules(json.load(open(RF))); L = labels(); res = {}
for name, lab in sorted(L.items()):
    f = f"{PD}/videos__{name}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); K, S = z["k2d"].astype(float), z["score"].astype(float); S = E.reject_outliers(K, S); n = len(K)
    sg = SigRG(K, S, np.zeros(n)); vis = (S[:, [5, 6, 11, 12]] > E.THR).all(1)
    ls, ok = sg.get("leg_split")
    W = dict(routine=vis, split=vis & ok & (ls >= 120), balance=vis & sg.balance_mask())
    out = []
    for r in RU:
        m = W[r["phase"]]
        if not r["predicates"] or m.sum() < 2:
            out.append(dict(rule_id=r["rule_id"], verdict="?", rho=None, why="no_window" if r["predicates"] else "visual")); continue
        e, _ = E.evaluate_rule(sg, r, m); e["rule_id"] = r["rule_id"]; out.append(e)
    res[name] = dict(**lab, rules=out, n=n, vis=float(vis.mean()), n_split=int(W["split"].sum()), n_balance=int(W["balance"].sum()))
json.dump(res, open(OUT, "w"), indent=0)
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))
ks = sorted(res); comp = np.array([np.mean([sig(r["rho"] / .5) for r in res[k]["rules"] if r["rho"] is not None] or [np.nan]) for k in ks])
y = np.array([res[k]["E"] for k in ks]); te = np.array([res[k]["split"] == "test" for k in ks]); ok = ~np.isnan(comp)
rng = np.random.default_rng(0)
def ci(a, b):
    bs = [spearmanr(a[i], b[i])[0] for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]; return [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
summ = dict(n=len(ks), n_test=int((ok & te).sum()), coverage=float(np.mean([r["rho"] is not None for k in ks for r in res[k]["rules"]])),
            rho_E_test=float(spearmanr(comp[ok & te], y[ok & te])[0]), rho_E_test_ci=ci(comp[ok & te], y[ok & te]),
            rho_E_train=float(spearmanr(comp[ok & ~te], y[ok & ~te])[0]), rho_E_all=float(spearmanr(comp[ok], y[ok])[0]),
            rho_D_all=float(spearmanr(comp[ok], np.array([res[k]["D"] for k in ks])[ok])[0]))
for app in ("Ball", "Clubs", "Hoop", "Ribbon"):
    m = ok & np.array([k.startswith(app) for k in ks]); summ[f"rho_E_{app}"] = float(spearmanr(comp[m], y[m])[0])
for r in RU:
    v = np.array([next((x["rho"] for x in res[k]["rules"] if x["rule_id"] == r["rule_id"] and x["rho"] is not None), np.nan) for k in ks]); m = ~np.isnan(v)
    summ[r["rule_id"]] = dict(coverage=float(m.mean()), pass_rate=float(np.mean(v[m] > 0)) if m.any() else None, rho_E=float(spearmanr(v[m], y[m])[0]) if m.sum() > 10 else None)
print(json.dumps(summ, indent=1)); json.dump(summ, open(OUT.replace(".json", "_summary.json"), "w"), indent=1)
