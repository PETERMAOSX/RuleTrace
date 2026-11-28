"""Evaluate the compiled diving rules (STL, quantitative robustness, 3-valued gating) on FineDiving clips.
Usage: python dive_eval.py rules.json pose_dir split(test|train) out.json"""
import json, sys, glob, re, os
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from safe_pkl import load
import os
D = os.environ.get("FD_ROOT", "data/finediving/")
COARSE = load(D + "FineDiving_coarse_annotation.pkl"); FINE = load(D + "FineDiving_fine-grained_annotation.pkl")
TYPES = load(D + "Sub_action_Types_Table.pkl")
SCALE = {"angle": 15.0, "ratio": 0.15, "splash": 0.02}
SIGKIND = {"elbow_min": "angle", "arm_spread": "ratio", "body_line": "angle", "knee_min": "angle", "knee_max": "angle", "hip_min": "angle", "hip_max": "angle", "toe_point": "angle",
           "tilt": "angle", "feet_dist": "ratio", "arms_over_head": "ratio", "splash": "splash"}
THR, MIN_OBS = 0.25, 0.5
VIS = float(os.environ.get("VIS", "0.3"))


def ang(a, b, c):
    u, w = a - b, c - b
    cos = (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12)]


def depth_scale(K3, S, grid=np.r_[0, np.logspace(0, 3.5, 36)]):
    """E8 (label-free): RTMW3D returns x, y in pixels but z in its own normalised unit. Per video, choose the z scale that
    makes the 3D bone lengths most constant over the confident frames (minimum mean coefficient of variation)."""
    good = (S[:, [5, 6, 11, 12, 13, 14, 15, 16]] > THR).all(1)
    if good.sum() < 8: return float(os.environ.get("ZSCALE_FALLBACK", "130"))
    X = K3[good]; cv = []
    for g in grid:
        Y = X.copy(); Y[..., 2] *= g
        L = np.stack([np.linalg.norm(Y[:, i] - Y[:, j], axis=1) for i, j in BONES], 1)
        cv.append(np.mean(L.std(0) / (L.mean(0) + 1e-8)))
    return float(grid[int(np.argmin(cv))])


class Sig:
    def __init__(self, K, S, splash, K3=None):
        self.K, self.S, self.splash = K, S, splash
        mode = os.environ.get("KP3D", "off")      # off | angles (joint angles from 3D) | all (angles and leg distance from 3D)
        self.A = K3 if (K3 is not None and mode in ("angles", "all")) else K
        self.D3 = K3 if (K3 is not None and mode == "all") else None
        sh, hp = (K[:, 5] + K[:, 6]) / 2, (K[:, 11] + K[:, 12]) / 2
        good = (S[:, [5, 6, 11, 12]] > THR).all(1)
        tl = np.linalg.norm(sh - hp, axis=1)
        self.torso = np.nanpercentile(tl[good], 75) if good.sum() > 3 else np.nan
        self.sh, self.hp, self.an = sh, hp, (K[:, 15] + K[:, 16]) / 2

    def ok(self, *ids):
        return (self.S[:, list(ids)] > THR).all(1)

    def get(self, name):
        K = self.K
        A = self.A
        if name in ("knee_min", "knee_max"):
            l, r = ang(A[:, 11], A[:, 13], A[:, 15]), ang(A[:, 12], A[:, 14], A[:, 16])
            ol, orr = self.ok(11, 13, 15), self.ok(12, 14, 16)
            l = np.where(ol, l, np.nan); r = np.where(orr, r, np.nan)
            f = np.fmin if name == "knee_min" else np.fmax
            return f(l, r), ol | orr
        if name in ("hip_min", "hip_max"):
            l, r = ang(A[:, 5], A[:, 11], A[:, 13]), ang(A[:, 6], A[:, 12], A[:, 14])
            ol, orr = self.ok(5, 11, 13), self.ok(6, 12, 14)
            l = np.where(ol, l, np.nan); r = np.where(orr, r, np.nan)
            f = np.fmin if name == "hip_min" else np.fmax
            return f(l, r), ol | orr
        if name == "body_line":
            return ang((A[:, 5] + A[:, 6]) / 2, (A[:, 11] + A[:, 12]) / 2, (A[:, 15] + A[:, 16]) / 2), self.ok(5, 6, 11, 12, 15, 16)
        if name == "toe_point":                          # knee-ankle-big toe
            tl, tr = (17, 20) if K.shape[1] == 133 else (20, 21)
            l, r = ang(A[:, 13], A[:, 15], A[:, tl]), ang(A[:, 14], A[:, 16], A[:, tr])
            ol, orr = self.ok(13, 15, tl), self.ok(14, 16, tr)
            return np.fmin(np.where(ol, l, np.nan), np.where(orr, r, np.nan)), ol | orr
        if name == "tilt":                               # body axis vs vertical, 0 = vertical (head up or down)
            v = self.sh - self.an
            return np.degrees(np.arccos(np.clip(np.abs(v[:, 1]) / (np.linalg.norm(v, axis=1) + 1e-8), 0, 1))), self.ok(5, 6, 15, 16)
        if name == "feet_dist":
            if self.D3 is not None:
                D = self.D3; t3 = np.linalg.norm((D[:, 5] + D[:, 6]) / 2 - (D[:, 11] + D[:, 12]) / 2, axis=1)
                g = (self.S[:, [5, 6, 11, 12]] > THR).all(1); T = np.nanpercentile(t3[g], 75) if g.sum() > 3 else np.nan
                return np.linalg.norm(D[:, 15] - D[:, 16], axis=1) / T, self.ok(15, 16)
            return np.linalg.norm(K[:, 15] - K[:, 16], axis=1) / self.torso, self.ok(15, 16)
        if name == "arms_over_head":                     # wrists beyond the shoulders along the hip->shoulder axis (+) or below (-)
            ax = self.sh - self.hp; ax = ax / (np.linalg.norm(ax, axis=1, keepdims=True) + 1e-8)
            p = np.stack([((K[:, w] - self.sh) * ax).sum(1) for w in (9, 10)], 1) / self.torso
            o = self.ok(5, 6, 11, 12, 9, 10)
            return p.mean(1), o
        if name == "elbow_min":
            l, r = ang(A[:, 5], A[:, 7], A[:, 9]), ang(A[:, 6], A[:, 8], A[:, 10])
            ol, orr = self.ok(5, 7, 9), self.ok(6, 8, 10)
            return np.fmin(np.where(ol, l, np.nan), np.where(orr, r, np.nan)), ol | orr
        if name == "arm_spread":                         # wrist distance from the body axis, in torso lengths (max of both)
            ax = self.sh - self.hp; n = np.linalg.norm(ax, axis=1, keepdims=True) + 1e-8; ax = ax / n
            d = []
            for w in (9, 10):
                v = K[:, w] - self.hp; d.append(np.abs(v[:, 0] * ax[:, 1] - v[:, 1] * ax[:, 0]))
            return np.fmax(*d) / self.torso, self.ok(5, 6, 11, 12, 9, 10)
        if name == "splash":
            return self.splash, np.ones(len(self.splash), bool)
        raise KeyError(name)


def rho_atom(sg, p, m):
    x, ok = sg.get(p["signal"]); x, ok = x[m], ok[m] & ~np.isnan(x[m])
    r = (x - p["value"]) if p["op"] == "ge" else (p["value"] - x)
    return np.where(ok, r / SCALE[SIGKIND[p["signal"]]], np.nan), x


def evaluate_rule(sg, rule, m):
    rows, meas = [], []
    for p in rule["predicates"]:
        r, x = rho_atom(sg, p, m); rows.append(r); meas.append(x)
    R = np.stack(rows)
    anyfalse = (np.nan_to_num(R, nan=np.inf) <= 0).any(0)
    rr = np.where(np.isnan(R).any(0) & ~anyfalse, np.nan, np.nanmin(np.where(np.isnan(R), np.inf, R), 0))
    obs = np.mean(~np.isnan(rr)) if len(rr) else 0.0
    if obs == 0:
        return dict(verdict="?", rho=None, observed=0.0, why="unobserved"), rr
    q = float(os.environ.get("G_QUANT", "0"))           # robust "globally": the q-quantile instead of the minimum (q=0 -> exact G)
    rho = (np.nanquantile(rr, q) if q > 0 else np.nanmin(rr)) if rule["temporal"] == "G" else np.nanmax(rr)
    v = "T" if rho > 0 else ("F" if obs >= MIN_OBS or rule["temporal"] == "G" else "?")
    return dict(verdict=v, rho=round(float(rho), 3), observed=round(float(obs), 2)), rr


def phases(labels):
    lab = [TYPES.get(int(x), "") for x in labels]
    n = len(lab); idx = np.arange(n)
    take = np.array([int(x) <= 7 for x in labels]); ent = np.array([int(x) == 36 for x in labels])
    fl = ~take & ~ent & np.array([int(x) != 38 for x in labels])
    pos = {"Pike": None, "Tuck": None, "Straight": None}
    posmask = {}
    for k in pos:
        posmask[k.lower()] = np.array([k in l for l in lab])
    e = idx[ent]
    pre = np.zeros(n, bool); spl = np.zeros(n, bool)
    if len(e):
        k = max(2, int(round(0.25 * len(e)))); pre[e[:k]] = True
        # include the last 3 flight frames before entry in the pre-entry window
        f = idx[fl]; pre[f[-3:]] = True if len(f) else False
        spl[e[int(0.4 * len(e)):]] = True
    soms = [l for l in lab if "Som" in l]
    head_first = any(".5 Som" in l for l in soms)
    return dict(takeoff=take, flight=fl, entry=spl, pre_entry=pre, pos=posmask, head_first=head_first)


def splash_curve(clip_dir, n):
    fs = sorted(glob.glob(clip_dir + "/*.jpg"))
    out = np.zeros(n)
    for i, f in enumerate(fs[:n]):
        im = cv2.imread(f); h = im.shape[0]
        hsv = cv2.cvtColor(im[h // 4:], cv2.COLOR_BGR2HSV)
        out[i] = ((hsv[..., 2] > 200) & (hsv[..., 1] < 50)).mean()
    return out


def reject_outliers(K, S, win=7, k=1.5):
    """frames whose body centre leaves the smoothed trajectory (tracker jumped to another person) become unobserved"""
    S = S.copy(); good = (S[:, [5, 6, 11, 12]] > THR).all(1)
    c = np.where(good[:, None], (K[:, 5] + K[:, 6] + K[:, 11] + K[:, 12]) / 4, np.nan)
    tl = np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=1)
    torso = np.nanmedian(np.where(good, tl, np.nan)) if good.any() else np.nan
    if np.isnan(torso): return S
    n = len(K); bad = np.zeros(n, bool)
    for i in range(n):
        lo, hi = max(0, i - win // 2), min(n, i + win // 2 + 1)
        seg = c[lo:hi]; fin = np.isfinite(seg).all(1)
        if fin.sum() >= 3 and np.isfinite(c[i]).all():
            med = np.median(seg[fin], 0)
            if np.linalg.norm(c[i] - med) > k * 2 * torso:
                bad[i] = True
    S[bad] = 0
    return S


def fill_gaps(K, S, maxgap):
    """E7 measurement option: a keypoint missing (score <= THR) for at most maxgap consecutive frames, with confident
    observations on both sides, is linearly interpolated; its score becomes the smaller of the two bracketing scores."""
    K, S = K.copy(), S.copy(); n = len(K)
    for j in range(min(K.shape[1], 23)):
        good = S[:, j] > THR; i = 0
        while i < n:
            if good[i]: i += 1; continue
            k = i
            while k < n and not good[k]: k += 1
            if i > 0 and k < n and k - i <= maxgap:
                for t in range(i, k):
                    w = (t - i + 1) / (k - i + 1); K[t, j] = (1 - w) * K[i - 1, j] + w * K[k, j]; S[t, j] = min(S[i - 1, j], S[k, j])
            i = k
    return K, S


def torso_vis(S, m):
    """visibility gate: all four torso points (default) or, with GATE_MODE=side, the better shoulder and the better hip"""
    T = S[m][:, [5, 6, 11, 12]]
    if os.environ.get("GATE_MODE", "all4") == "side": return np.median(np.minimum(T[:, :2].max(1), T[:, 2:].max(1)))
    return np.median(T.min(1))


def run(rules, pose_dir, split, out):
    keys = load(D + f"{split}_split.pkl")
    res = {}
    for key in keys:
        if "ynchron" in key[0]:
            continue
        a, b = key; f = Path(pose_dir) / f"{a}__{b}.npz"
        if not f.exists():
            continue
        z = np.load(f); K, S = z["k2d"].astype(float), z["score"].astype(float)
        K3 = None
        if os.environ.get("KP3D", "off") != "off" and "k3d" in z.files:
            K3 = z["k3d"].astype(float); K3[..., 2] *= depth_scale(K3, S)
        S = reject_outliers(K, S)
        if int(os.environ.get("FILL", "0")) > 0: K, S = fill_gaps(K, S, int(os.environ["FILL"]))
        fine = FINE[key]; lab = fine["frames_labels"]; n = min(len(lab), len(K)); K, S, lab = K[:n], S[:n], lab[:n]
        K3 = K3[:n] if K3 is not None else None
        ph = phases(lab)
        clip = f"{D}FINADiving_MTL_256s/{a}/{b}"
        spl = splash_curve(clip, n)
        base = np.median(spl[ph["flight"]]) if ph["flight"].any() else np.median(spl)
        sg = Sig(K, S, np.clip(spl - base, 0, None), K3)
        code = COARSE[key]["action_type"]; posl = {"a": "straight", "b": "pike", "c": "tuck", "d": "free"}[code[-1]]
        out_r = []
        for r in rules:
            w = r["when"]
            if w.startswith("pos=") and w[4:] != posl: continue
            if w == "head_first" and not ph["head_first"]: continue
            if w == "feet_first" and ph["head_first"]: continue
            m = ph["pos"][posl] if r["phase"] == "flight_pos" else ph[r["phase"]]
            if r["phase"] == "flight_pos" and not m.any():
                m = ph["flight"]
            if not m.any():
                out_r.append(dict(rule_id=r["rule_id"], verdict="?", rho=None, why="no_window")); continue
            if r["part"] != "visual":
                need = {5, 6, 11, 12}
                if torso_vis(S, m) < VIS:
                    out_r.append(dict(rule_id=r["rule_id"], verdict="?", rho=None, why="low_visibility")); continue
            e, _ = evaluate_rule(sg, r, m); e["rule_id"] = r["rule_id"]; out_r.append(e)
        js = COARSE[key]["judge_scores"]
        res[f"{a}__{b}"] = dict(action=code, dd=COARSE[key]["difficulty"], score=COARSE[key]["dive_score"], judge_mean=float(np.mean(js)),
                                judges=list(map(float, js)), pos=posl, head_first=ph["head_first"], rules=out_r, n=n,
                                pose_conf=float(np.mean(S[:, :17])))
    json.dump(res, open(out, "w"), indent=0)
    return res


if __name__ == "__main__":
    R = json.load(open(sys.argv[1]))["rules"]
    res = run(R, sys.argv[2], sys.argv[3], sys.argv[4])
    print(len(res), "clips")
