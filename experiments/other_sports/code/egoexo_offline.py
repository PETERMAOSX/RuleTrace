"""Offline evaluation of EgoExo-Fitness key-point rules on dumped pose signals.
Rule sets: compiled (qwen3.8, as is), audited, audited + train-calibrated (loosen-only, like exemplar calibration),
audited + train-fitted (threshold chosen within the same bounds to maximise balanced accuracy; an upper bound, not zero-shot).
Calibration uses the train split only; all metrics are on the test split (split by record, i.e. by participant session).
Usage: python egoexo_offline.py <dump.npz> <compiled.json> <audited.json> <out_dir>"""
import json, sys, os, hashlib, copy
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
NPZ, CF, AF, OD = sys.argv[1:5]; os.makedirs(OD, exist_ok=True)
M = json.load(open(NPZ.replace(".npz", "_meta.json"))); SIGS = M["sigs"]; META = M["meta"]
Z = np.load(NPZ); SER = {k.replace("|", "/"): Z[k] for k in Z.files}
KIND = {s: ("angle" if s in ("knee_min", "knee_max", "hip_min", "hip_max", "body_line", "elbow_min", "elbow_max", "trunk_lean", "thigh_elev_max", "head_tilt") else "ratio") for s in SIGS}
SCALE = {"angle": 15.0, "ratio": 0.15}; CAP = {"angle": 20.0, "ratio": 0.3}
Q = float(os.environ.get("G_QUANT", "0.1")); MIN_OBS = 0.5


def split(rec):  # participant id = record name without the take suffix if present; hash -> 50/50
    pid = rec
    return "train" if int(hashlib.md5(pid.encode()).hexdigest(), 16) % 2 == 0 else "test"


def norm_rules(R):
    out = {}
    for act, v in R.items():
        its = []
        for it in v["items"]:
            ps = [p for p in it.get("predicates") or [] if isinstance(p, dict) and p.get("signal") in SIGS and p.get("op") in ("ge", "le")
                  and isinstance(p.get("value"), (int, float))]
            its.append(dict(temporal=it.get("temporal") if it.get("temporal") in ("F", "G") else "F", predicates=ps))
        out[act] = its
    return out


def evaluate(X, rule):
    if not rule["predicates"]: return "visual", None
    rows = []
    for p in rule["predicates"]:
        x = X[SIGS.index(p["signal"])].astype(float); r = (x - p["value"]) if p["op"] == "ge" else (p["value"] - x)
        rows.append(r / SCALE[KIND[p["signal"]]])
    R = np.stack(rows); anyfalse = (np.nan_to_num(R, nan=np.inf) <= 0).any(0)
    rr = np.where(np.isnan(R).any(0) & ~anyfalse, np.nan, np.nanmin(np.where(np.isnan(R), np.inf, R), 0))
    obs = np.mean(~np.isnan(rr))
    if obs == 0: return "?", None
    rho = (np.nanquantile(rr, Q) if Q > 0 else np.nanmin(rr)) if rule["temporal"] == "G" else np.nanmax(rr)
    return ("T" if rho > 0 else ("F" if obs >= MIN_OBS or rule["temporal"] == "G" else "?")), float(rho)


def achieved(X, p, temporal):
    x = X[SIGS.index(p["signal"])].astype(float); x = x[~np.isnan(x)]
    if len(x) < 5: return None
    if temporal == "F": return x.max() if p["op"] == "ge" else x.min()
    return np.quantile(x, Q) if p["op"] == "ge" else np.quantile(x, 1 - Q)


def labels(key, i):
    return [a["kpv"][i] for a in META[key]["ann"] if i < len(a["kpv"])]


def calibrate(RS, keys, mode):
    out = copy.deepcopy(RS); log = []
    for act, its in out.items():
        ks = [k for k in keys if META[k]["action"] == act]
        for i, it in enumerate(its):
            for p in it["predicates"]:
                cap = CAP[KIND[p["signal"]]]; v0 = p["value"]
                pos = [achieved(SER[k], p, it["temporal"]) for k in ks if labels(k, i) and all(labels(k, i))]
                neg = [achieved(SER[k], p, it["temporal"]) for k in ks if labels(k, i) and not any(labels(k, i))]
                pos = [a for a in pos if a is not None]; neg = [a for a in neg if a is not None]
                if len(pos) < 5: continue
                if mode == "loosen":   # exemplar-style: shift so that 80% of compliant train performances pass, loosening only
                    v = min(v0, np.quantile(pos, .2)) if p["op"] == "ge" else max(v0, np.quantile(pos, .8))
                else:                  # fitted: balanced accuracy over a grid within +-cap
                    if len(neg) < 3: continue
                    best = (-1, v0)
                    for v in np.linspace(v0 - cap, v0 + cap, 41):
                        tp = np.mean([(a >= v) if p["op"] == "ge" else (a <= v) for a in pos]); tn = np.mean([(a < v) if p["op"] == "ge" else (a > v) for a in neg])
                        if (tp + tn) / 2 > best[0] + 1e-9: best = ((tp + tn) / 2, v)
                    v = best[1]
                v = float(np.clip(v, v0 - cap, v0 + cap)); log.append(dict(action=act, kp=i, signal=p["signal"], op=p["op"], v0=v0, v=round(v, 3)))
                p["value"] = v
    return out, log


def kappa(a, b):
    a, b = np.array(a, float), np.array(b, float); po = np.mean(a == b); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool)
    return float(mannwhitneyu(s[y], s[~y]).statistic / (y.sum() * (~y).sum())) if y.any() and (~y).any() else None


def metrics(RS, keys, rng=np.random.default_rng(0)):
    rows = []                                      # (key, action, kp, verdict, rho, label)
    nkp = nmeas = 0; comp, qs = [], []
    for k in keys:
        act = META[k]["action"]
        if act not in RS: continue
        X = SER[k]; us = []
        for i, it in enumerate(RS[act]):
            labs = labels(k, i)
            if not labs: continue
            nkp += 1; v, rho = evaluate(X, it)
            if v in ("T", "F"):
                nmeas += 1; us.append(1 / (1 + np.exp(-np.clip(rho, -50, 50) / .5)))
                for l in labs: rows.append((k, act, i, v == "T", rho, l))
        if us: comp.append(np.mean(us)); qs.append(np.mean([a["score"] for a in META[k]["ann"]]))
    s = np.array([-r[4] for r in rows]); y = np.array([not r[5] for r in rows]); rec = np.array([META[r[0]]["rec"] for r in rows])
    urec = np.unique(rec); idx = {u: np.where(rec == u)[0] for u in urec}; bs = []
    for _ in range(500):
        ii = np.concatenate([idx[u] for u in rng.choice(urec, len(urec))]); a = auc(s[ii], y[ii])
        if a is not None: bs.append(a)
    hum = [(labels(k, i)[0], labels(k, i)[1]) for k in keys if META[k]["action"] in RS for i in range(len(RS[META[k]["action"]])) if len(labels(k, i)) >= 2]
    per, perk = {}, {}
    for r in rows: per.setdefault(r[1], []).append((-r[4], not r[5])); perk.setdefault(f"{r[1]}#{r[2]}", []).append((-r[4], not r[5]))
    return dict(n_instances=len(keys), coverage=nmeas / max(nkp, 1), n_pairs=len(rows), false_rate=float(y.mean()) if len(y) else None,
                auc=auc(s, y), auc_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))] if bs else None,
                kappa_sys=kappa([r[3] for r in rows], [r[5] for r in rows]) if rows else None,
                kappa_hum=kappa([h[0] for h in hum], [h[1] for h in hum]) if hum else None,
                agree_sys=float(np.mean([r[3] == r[5] for r in rows])) if rows else None,
                bacc_sys=float((np.mean([r[3] for r in rows if r[5]]) + np.mean([not r[3] for r in rows if not r[5]])) / 2) if rows and not y.all() and y.any() else None,
                agree_hum=float(np.mean([h[0] == h[1] for h in hum])) if hum else None,
                rho_quality=float(spearmanr(comp, qs)[0]) if len(qs) > 3 else None, n_quality=len(qs),
                per_action_auc={a: auc([x[0] for x in z], [x[1] for x in z]) for a, z in sorted(per.items())},
                per_kp=({a: (auc([x[0] for x in z], [x[1] for x in z]), len(z), int(sum(x[1] for x in z))) for a, z in sorted(perk.items())}))


keys = sorted(SER); tr = [k for k in keys if split(META[k].get("actor", META[k]["rec"])) == "train"]; te = [k for k in keys if split(META[k].get("actor", META[k]["rec"])) == "test"]
print(f"{len(keys)} instances, {len({META[k]['rec'] for k in keys})} records, {len({META[k].get('actor') for k in keys})} participants; train {len(tr)}, test {len(te)}")
C = norm_rules(json.load(open(CF))); A = norm_rules(json.load(open(AF)))
AL, log_l = calibrate(A, tr, "loosen"); AF_, log_f = calibrate(A, tr, "fit")
def validate(RS, keys, min_neg=10):   # keep only key points whose violation margin separates annotator-False from True on TRAIN (AUC > 0.5)
    pk = metrics(RS, keys)["per_kp"]; out = copy.deepcopy(RS); dropped = []
    for act, its in out.items():
        for i, it in enumerate(its):
            a = pk.get(f"{act}#{i}")
            if it["predicates"] and a and a[2] >= min_neg and (a[0] is None or a[0] <= 0.5):
                it["predicates"] = []; dropped.append(f"{act}#{i}")
    return out, dropped
AV, dropped = validate(AL, tr)
res = {"compiled": metrics(C, te), "audited": metrics(A, te), "audited+calib": metrics(AL, te), "audited+fit(upper bound)": metrics(AF_, te), "audited+calib+train-validated": metrics(AV, te),
       "compiled_all": metrics(C, keys)}
json.dump(dict(results=res, calib_loosen=log_l, calib_fit=log_f, dropped_by_train_validation=dropped, G_QUANT=Q, split=dict(train=len(tr), test=len(te))), open(f"{OD}/egoexo_v2.json", "w"), indent=1)
json.dump(AL, open(f"{OD}/rules_egoexo_audited_calib.json", "w"), indent=1)
res_tr = {"audited+calib+train-validated(TRAIN)": metrics(AV, tr), "compiled(TRAIN)": metrics(C, tr)}
json.dump(res_tr, open(f"{OD}/egoexo_train_metrics.json", "w"), indent=1)
res.update(res_tr)
for n, r in res.items():
    print(f"{n:26s} cov {r['coverage']:.2f} AUC {r['auc']:.3f} [{r['auc_ci'][0]:.2f},{r['auc_ci'][1]:.2f}] kappa {r['kappa_sys']:.3f} (hum {r['kappa_hum']:.3f}) "
          f"agree {r['agree_sys']:.2f} (hum {r['agree_hum']:.2f}) rhoQ {r['rho_quality']:.3f} n={r['n_pairs']}")
