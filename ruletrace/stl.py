"""Rule evaluation: STL quantitative robustness on pose signals with three-valued (Kleene) verdicts and gating.

rho(atom) is in natural units divided by a per-signal scale so that conjunction (min) and disjunction (max) are
comparable. Temporal F = max over frames in the count window, G = min. Verdict: T if rho > 0; F if rho <= 0 and at
least MIN_OBS of the window was observed; '?' otherwise. A satisfied disjunct makes a formula T regardless of unknowns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KP = dict(nose=0, L_ear=3, R_ear=4, L_sh=5, R_sh=6, L_el=7, R_el=8, L_wr=9, R_wr=10, L_hip=11, R_hip=12,
          L_kn=13, R_kn=14, L_an=15, R_an=16)
SEGS = {"L_upperarm": ("L_sh", "L_el"), "L_forearm": ("L_el", "L_wr"), "L_arm": ("L_sh", "L_wr"),
        "R_upperarm": ("R_sh", "R_el"), "R_forearm": ("R_el", "R_wr"), "R_arm": ("R_sh", "R_wr"),
        "L_thigh": ("L_hip", "L_kn"), "L_shank": ("L_kn", "L_an"), "R_thigh": ("R_hip", "R_kn"), "R_shank": ("R_kn", "R_an")}
JOINTS = {"L_elbow": ("L_sh", "L_el", "L_wr"), "R_elbow": ("R_sh", "R_el", "R_wr"),
          "L_knee": ("L_hip", "L_kn", "L_an"), "R_knee": ("R_hip", "R_kn", "R_an")}
SCALE = {"elev": 15.0, "joint": 15.0, "between": 15.0, "dist": 0.1, "feet_sep": 0.2, "shoulder_lift": 0.03}
SIGNAL_ORDER = list(SCALE)
THR = 0.4          # keypoint confidence for "observed"
MIN_OBS = 0.5      # fraction of the window that must be observed for a False verdict


@dataclass
class GateConfig:
    enabled: bool = True
    ratio: float = 0.55   # side-on if 2D shoulder-width/torso < ratio x the performer's frontal reference (~cos 57 deg)
    vis: float = 0.5      # median min-confidence of the keypoints a rule needs


class Signals:
    """Per-frame geometric signals of one performance. `k2d` (pixels) enables the viewpoint gate."""

    def __init__(self, sig, k2d=None, hybrid=False, gate: GateConfig | None = None):
        self.gate = gate or GateConfig()
        self.P, self.S, self.t = sig["P"], sig["score"], sig["t"]
        self.facing = np.ones(len(self.t)); self.frontal = np.ones(len(self.t), bool)
        if k2d is not None:
            k = np.asarray(k2d)[:, :17]
            sw = np.linalg.norm(k[:, 5] - k[:, 6], axis=1)
            tl = np.linalg.norm((k[:, 5] + k[:, 6]) / 2 - (k[:, 11] + k[:, 12]) / 2, axis=1)
            r = sw / (tl + 1e-6)
            ref = np.nanpercentile(r, 90)
            self.facing = r / ref
            self.frontal = self.facing >= self.gate.ratio
        if hybrid and k2d is not None:   # 2D image geometry for frontal-plane signals, 3D for joint angles
            P2 = np.zeros_like(self.P); P2[..., :2] = np.asarray(k2d)[:, :17]; P2[..., 1] *= -1
            self.P3, self.P2 = self.P, P2
        else:
            self.P3 = self.P2 = self.P
        self._geo = {}
        for P in (self.P3, self.P2):
            hp = (P[:, 11] + P[:, 12]) / 2; sh = (P[:, 5] + P[:, 6]) / 2
            self._geo[id(P)] = (np.nanmedian(np.linalg.norm(sh - hp, axis=1)), hp, sh)
        self._use(self.P3)

    def _use(self, P):
        self.P = P
        self.torso, self.hip_mid, self.sh_mid = self._geo[id(P)]

    def pt(self, name):
        P, S = self.P, self.S
        if name in ("L_wrist", "R_wrist", "L_hip", "R_hip", "L_ankle", "R_ankle", "L_knee", "R_knee", "nose"):
            k = KP[{"L_wrist": "L_wr", "R_wrist": "R_wr", "L_ankle": "L_an", "R_ankle": "R_an",
                    "L_knee": "L_kn", "R_knee": "R_kn"}.get(name, name)]
            return P[:, k], S[:, k] > THR
        if name == "head_back":
            return (P[:, 3] + P[:, 4]) / 2, (S[:, 3] > THR) | (S[:, 4] > THR)
        if name in ("waist_L", "waist_R"):
            k, ks = (11, 5) if name == "waist_L" else (12, 6)
            return P[:, k] + 0.2 * (P[:, ks] - P[:, k]), (S[:, k] > THR) & (S[:, ks] > THR)
        if name == "belly":
            return self.hip_mid + 0.35 * (self.sh_mid - self.hip_mid), (S[:, [5, 6, 11, 12]] > THR).all(1)
        raise KeyError(name)

    def vec(self, a, b):
        ia, ib = KP[a], KP[b]
        return self.P[:, ib] - self.P[:, ia], (self.S[:, ia] > THR) & (self.S[:, ib] > THR)

    def signal(self, name, args):
        self._use(self.P3 if name in ("joint", "between") else self.P2)
        return self._signal(name, args)

    def _signal(self, name, args):
        if name == "elev":
            v, ok = self.vec(*SEGS[args[0]])
            return np.degrees(np.arcsin(np.clip(v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))), ok
        if name == "joint":
            a, b, c = JOINTS[args[0]]
            u, o1 = self.vec(b, a); w, o2 = self.vec(b, c)
            cos = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-8)
            return np.degrees(np.arccos(np.clip(cos, -1, 1))), o1 & o2
        if name == "between":
            u, o1 = self.vec(*SEGS[args[0]]); w, o2 = self.vec(*SEGS[args[1]])
            cos = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-8)
            return np.degrees(np.arccos(np.clip(cos, -1, 1))), o1 & o2
        if name == "dist":
            (pa, oa), (pb, ob) = self.pt(args[0]), self.pt(args[1])
            return np.linalg.norm(pa - pb, axis=1) / self.torso, oa & ob
        if name == "feet_sep":
            la, ra = self.P[:, 15], self.P[:, 16]; lh, rh = self.P[:, 11], self.P[:, 12]
            ok = (self.S[:, [11, 12, 15, 16]] > THR).all(1)
            return np.linalg.norm(la - ra, axis=1) / (np.linalg.norm(lh - rh, axis=1) + 1e-8), ok
        if name == "shoulder_lift":
            me, ot = (5, 6) if args[0] == "L" else (6, 5)
            return (self.P[:, me, 1] - self.P[:, ot, 1]) / self.torso, (self.S[:, [5, 6]] > THR).all(1)
        raise KeyError(name)


def atom_rho(sg, p, m):
    x, ok = sg.signal(p["signal"], p["args"])
    x, ok = x[m], ok[m]
    v = p["value"]
    r = {"approx": lambda: p["tol"] - np.abs(x - v), "ge": lambda: x - v, "le": lambda: v - x}[p["op"]]()
    return r / SCALE[p["signal"]], ok, x


def formula_rho(sg, preds, m):
    """Conjunction of predicates (atoms or any_of groups): per-frame rho (NaN = unknown) + measured values per atom."""
    rows, meas = [], []
    for p in preds:
        if "any_of" in p:
            G = np.stack([formula_rho(sg, g, m)[0] for g in p["any_of"]])
            with np.errstate(all="ignore"):
                r = np.where(np.isnan(G).all(0), np.nan, np.nanmax(np.where(np.isnan(G), -np.inf, G), 0))
            r[np.isinf(r)] = np.nan
            rows.append(r); meas.append(None)
        else:
            r, ok, x = atom_rho(sg, p, m)
            rows.append(np.where(ok, r, np.nan)); meas.append(x)
    R = np.stack(rows)
    anyfalse = (np.nan_to_num(R, nan=np.inf) <= 0).any(0)
    rr = np.where(np.isnan(R).any(0) & ~anyfalse, np.nan, np.nanmin(np.where(np.isnan(R), np.inf, R), 0))
    return rr, meas


def iter_atoms(preds):
    for p in preds:
        if "any_of" in p:
            for g in p["any_of"]:
                yield from iter_atoms(g)
        else:
            yield p


_PT_KP = {"L_wrist": ["L_wr"], "R_wrist": ["R_wr"], "L_hip": ["L_hip"], "R_hip": ["R_hip"], "L_ankle": ["L_an"], "R_ankle": ["R_an"],
          "L_knee": ["L_kn"], "R_knee": ["R_kn"], "nose": ["nose"], "head_back": ["L_ear", "R_ear"], "waist_L": ["L_hip", "L_sh"],
          "waist_R": ["R_hip", "R_sh"], "belly": ["L_sh", "R_sh", "L_hip", "R_hip"]}


def keypoints_of(p):
    s, a = p["signal"], p["args"]
    if s == "elev": return list(SEGS[a[0]])
    if s == "joint": return list(JOINTS[a[0]])
    if s == "between": return list(SEGS[a[0]]) + list(SEGS[a[1]])
    if s == "dist": return _PT_KP[a[0]] + _PT_KP[a[1]]
    if s == "feet_sep": return ["L_hip", "R_hip", "L_an", "R_an"]
    if s == "shoulder_lift": return ["L_sh", "R_sh"]
    return []


def window_mask(sg, rule, count):
    T = count["end"] - count["start"]
    w0, w1 = rule.get("window_beats", [-0.5, 0.5])
    return (sg.t >= count["beat_time"] + w0 * T) & (sg.t < count["beat_time"] + w1 * T)


def evaluate(sg: Signals, instances, counts):
    """Evaluate every rule instance on its count window. Returns one record per instance (same order)."""
    win = {c["count"]: c for c in counts}
    out = []
    for r in instances:
        c = win[r["count"]]
        m = window_mask(sg, r, c)
        rec = dict(rule_id=r["rule_id"], count=r["count"])
        if sg.gate.enabled and m.any():
            if sg.frontal[m].mean() < 0.5:
                out.append(dict(rec, verdict="?", rho=None, why="side_view", facing=round(float(np.mean(sg.facing[m])), 2))); continue
            need = sorted({KP[e] for p in iter_atoms(r["predicates"]) for e in keypoints_of(p)})
            if need and np.median(sg.S[m][:, need].min(1)) < sg.gate.vis:
                out.append(dict(rec, verdict="?", rho=None, why="low_visibility")); continue
        if not r["predicates"]:
            out.append(dict(rec, verdict="visual", rho=None)); continue
        if c["status"] == "out_of_video" or m.sum() == 0:
            out.append(dict(rec, verdict="?", rho=None, why="out_of_video")); continue
        rr, meas = formula_rho(sg, r["predicates"], m)
        obs = float(np.mean(~np.isnan(rr)))
        with np.errstate(all="ignore"):
            rho = (np.nanmin(rr) if r.get("temporal", "F") == "G" else np.nanmax(rr)) if obs > 0 else np.nan
        v = "T" if (not np.isnan(rho) and rho > 0) else ("F" if (not np.isnan(rho) and obs >= MIN_OBS) else "?")
        k = int(np.nanargmax(rr)) if obs > 0 else None
        out.append(dict(rec, verdict=v, rho=None if np.isnan(rho) else round(float(rho), 3), observed=round(obs, 2),
                        best_t=None if k is None else round(float(sg.t[m][k]), 3),
                        measured=[None if x is None or k is None else round(float(x[k]), 1) for x in meas],
                        **({} if v != "?" else dict(why="partly_observed"))))
    return out
