"""Rule evaluation on AQA-7 (diving, gym_vault, trampoline) without phase labels.
Usage: FD_ROOT=... python aqa7_eval.py <aqa7 root> <pose_dir> <out.json>"""
import json, os, sys, glob
import numpy as np
from scipy.io import loadmat
from scipy.signal import find_peaks
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dive_eval as E

ROOT, PD, OUT = sys.argv[1:4]
RU = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_aqa7_v1.json")))["sports"]
DIVE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_diving_v1.json")))["rules"]
CLS = {1: "diving", 2: "gym_vault", 3: "ski_big_air", 4: "snowboard_big_air", 5: "sync_diving_3m", 6: "sync_diving_10m"}


def scores():
    S = {}
    for f in glob.glob(f"{ROOT}/AQA-7/Split_4/*.mat"):
        m = loadmat(f); L = [v for k, v in m.items() if not k.startswith("__")][0]
        for c, i, s in L:
            S[(CLS[int(c)], int(i))] = float(s)
    t = loadmat(f"{ROOT}/trampoline_scores.mat")["scores"].ravel()
    for i, s in enumerate(t):
        S[("trampoline", i + 1)] = float(s)
    return S


def fd_template():
    """median phase proportions of FineDiving individual dives (take-off end, entry start), transferred to AQA-7 diving"""
    te, es = [], []
    for k, v in E.FINE.items():
        if "ynchron" in k[0]: continue
        lab = v["frames_labels"]; n = len(lab)
        t = np.where(lab <= 7)[0]; e = np.where(lab == 36)[0]
        if len(t) and len(e):
            te.append((t[-1] + 1) / n); es.append(e[0] / n)
    return float(np.median(te)), float(np.median(es))


def win(n, a, b):
    m = np.zeros(n, bool); m[int(a * n):max(int(b * n), int(a * n) + 1)] = True; return m


def eval_rules(sg, S, rules, wins):
    out = []
    for r in rules:
        m = wins.get(r["phase"])
        if m is None or not m.any():
            out.append(dict(rule_id=r["rule_id"], verdict="?", rho=None, why="no_window")); continue
        if r.get("part") != "visual" and np.median(S[m][:, [5, 6, 11, 12]].min(1)) < E.VIS:
            out.append(dict(rule_id=r["rule_id"], verdict="?", rho=None, why="low_visibility")); continue
        if "predicates_any" in r:
            best = None
            for g in r["predicates_any"]:
                e, _ = E.evaluate_rule(sg, dict(r, predicates=g), m)
                if e["rho"] is not None and (best is None or best["rho"] is None or e["rho"] > best["rho"]): best = e
            e = best or dict(verdict="?", rho=None)
        else:
            e, _ = E.evaluate_rule(sg, r, m)
        e["rule_id"] = r["rule_id"]; out.append(e)
    return out


def infer_position(sg, m):
    h, _ = sg.get("hip_min"); k, _ = sg.get("knee_min")
    h, k = h[m], k[m]
    if np.isnan(h).all(): return "unknown"
    hp, kp = np.nanpercentile(h, 20), np.nanpercentile(k, 20) if not np.isnan(k).all() else 180
    return "tuck" if hp <= 135 and kp <= 135 else ("pike" if hp <= 135 else "straight")


def elements(sg, S):
    """trampoline: bed contacts = lowest hip positions (max image y); period from autocorrelation of hip height"""
    y = sg.hp[:, 1].copy(); ok = (S[:, [11, 12]] > E.THR).all(1)
    if ok.sum() < 20: return [], 0
    idx = np.arange(len(y)); y = np.interp(idx, idx[ok], y[ok])
    yc = y - y.mean(); ac = np.correlate(yc, yc, "full")[len(y) - 1:]; ac /= ac[0] + 1e-9
    pk, _ = find_peaks(ac[10:200]); P = int(pk[np.argmax(ac[10:200][pk])] + 10) if len(pk) else 60
    lows, _ = find_peaks(y, distance=int(0.6 * P), prominence=0.3 * np.ptp(y) / 2)
    return [(a, b) for a, b in zip(lows[:-1], lows[1:])], P


res = {}; SC = scores(); T_END, E_START = fd_template()
for f in sorted(glob.glob(f"{PD}/*.npz")):
    sport, num = os.path.basename(f)[:-4].split("__"); num = int(num)
    if sport not in ("diving", "gym_vault", "trampoline") or (sport, num) not in SC: continue
    z = np.load(f); K, S = z["k2d"].astype(float), z["score"].astype(float); S = E.reject_outliers(K, S); n = len(K)
    sg = E.Sig(K, S, np.zeros(n))
    info = dict(sport=sport, score=SC[(sport, num)], pose_conf=float(np.mean(S[:, :17])))
    if sport == "diving":
        fl = win(n, T_END, E_START); pre = win(n, E_START - 0.03, E_START + 0.12)
        W = dict(takeoff=win(n, 0, T_END), flight=fl, pre_entry=pre)
        pos = infer_position(sg, win(n, T_END + 0.1, E_START - 0.05)); W["flight_pos"] = fl; info["pos"] = pos
        rules = [r for r in DIVE if r["rule_id"] not in ("D10", "D11", "D12") and (not r["when"].startswith("pos=") or r["when"][4:] == pos)]
        info["rules"] = eval_rules(sg, S, rules, W)
    elif sport == "gym_vault":
        V = RU["gym_vault"]; W = {k: win(n, *v) for k, v in V["phases"].items()}
        info["rules"] = eval_rules(sg, S, V["rules"], W)
    else:
        els, P = elements(sg, S); info["period"] = P; info["n_elements"] = len(els); rr = []
        for j, (a, b) in enumerate(els):
            L = b - a; mid = np.zeros(n, bool); mid[a + L // 4: b - L // 4] = True; end = np.zeros(n, bool); end[b - max(2, L // 4): b] = True
            for e in eval_rules(sg, S, RU["trampoline"]["rules"], dict(element_mid=mid, element_end=end)):
                e["element"] = j; rr.append(e)
        info["rules"] = rr
    res[f"{sport}__{num:03d}"] = info
json.dump(res, open(OUT, "w"), indent=0)
from collections import Counter
print(Counter(v["sport"] for v in res.values()))
