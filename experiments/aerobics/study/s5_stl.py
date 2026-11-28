"""S5a: evaluate compiled rules on pose signals with STL quantitative robustness + 3-valued verdicts.

rho(atom) in natural units -> normalised by a per-signal scale so conjunction (min) / disjunction (max)
are comparable. Temporal F = max over frames in the count window, G = min.
Verdict: T if rho>0 on a sufficiently observed window; F if rho<=0 and >= MIN_OBS of frames observed;
'?' otherwise (Kleene semantics: a satisfied disjunct makes the formula T regardless of unknowns).
"""
import argparse, json
import numpy as np
from common import ROOT, DUPS, grade
from posefeat import load_signals

KP = dict(nose=0, L_ear=3, R_ear=4, L_sh=5, R_sh=6, L_el=7, R_el=8, L_wr=9, R_wr=10, L_hip=11, R_hip=12,
          L_kn=13, R_kn=14, L_an=15, R_an=16)
SEGS = {"L_upperarm": ("L_sh", "L_el"), "L_forearm": ("L_el", "L_wr"), "L_arm": ("L_sh", "L_wr"),
        "R_upperarm": ("R_sh", "R_el"), "R_forearm": ("R_el", "R_wr"), "R_arm": ("R_sh", "R_wr"),
        "L_thigh": ("L_hip", "L_kn"), "L_shank": ("L_kn", "L_an"), "R_thigh": ("R_hip", "R_kn"), "R_shank": ("R_kn", "R_an")}
JOINTS = {"L_elbow": ("L_sh", "L_el", "L_wr"), "R_elbow": ("R_sh", "R_el", "R_wr"),
          "L_knee": ("L_hip", "L_kn", "L_an"), "R_knee": ("R_hip", "R_kn", "R_an")}
SCALE = {"elev": 15.0, "joint": 15.0, "between": 15.0, "dist": 0.1, "feet_sep": 0.2, "shoulder_lift": 0.03}
THR, MIN_OBS = 0.4, 0.5
import os
ATOM_F = os.environ.get("AQA_ATOMF") == "1"
HYBRID = os.environ.get("AQA_HYBRID") == "1"
GATE = os.environ.get("AQA_GATE") == "1"   # step 1: viewpoint + visibility gating -> '?'
GATE_RATIO, GATE_VIS = 0.55, 0.5           # side-on if 2D shoulder-width/torso < 0.55 x frontal reference (~cos 57 deg)  # 2D image coords for elev/dist/shoulder (frontal-plane), 3D for joint/between


class Signals:
    def __init__(self, sig, k2d=None):
        self.P, self.S, self.t = sig["P"], sig["score"], sig["t"]
        self.frontal = np.ones(len(self.t), bool)
        if k2d is not None:
            k = k2d[:, :17]
            sw = np.linalg.norm(k[:, 5] - k[:, 6], axis=1)
            tl = np.linalg.norm((k[:, 5] + k[:, 6]) / 2 - (k[:, 11] + k[:, 12]) / 2, axis=1)
            r = sw / (tl + 1e-6)
            ref = np.nanpercentile(r, 90)          # this performer's frontal shoulder/torso ratio
            self.facing = r / ref                  # ~1 frontal, ~0 side-on (|cos yaw| proxy)
            self.frontal = self.facing >= GATE_RATIO
        if HYBRID and k2d is not None:
            P2 = np.zeros_like(self.P); P2[..., :2] = k2d[:, :17]; P2[..., 1] *= -1
            self.P3, self.P2 = self.P, P2
        else:
            self.P3 = self.P2 = self.P
        self._geo = {}
        for name, P in (("3", self.P3), ("2", self.P2)):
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
    """Conjunction of preds (each atom or any_of). Returns per-frame rho (nan = unobserved) + measured values."""
    rows, meas = [], []
    for p in preds:
        if "any_of" in p:
            grs = [formula_rho(sg, g, m)[0] for g in p["any_of"]]
            G = np.stack(grs)
            # Kleene OR: max over observed; if any observed group true -> true even if others unknown
            r = np.where(np.isnan(G).all(0), np.nan, np.nanmax(np.where(np.isnan(G), -np.inf, G), 0))
            r[np.isinf(r)] = np.nan
            rows.append(r); meas.append(None)
        else:
            r, ok, x = atom_rho(sg, p, m)
            rows.append(np.where(ok, r, np.nan)); meas.append(x)
    R = np.stack(rows)
    # Kleene AND per frame: false if any observed false; unknown if any unknown and none false
    anyfalse = (np.nan_to_num(R, nan=np.inf) <= 0).any(0)
    rr = np.where(np.isnan(R).any(0) & ~anyfalse, np.nan, np.nanmin(np.where(np.isnan(R), np.inf, R), 0))
    return rr, meas


def formula_rho_atomF(sg, preds, m, G=False):
    """AND over atoms of (F over frames of atom): each requirement may be met at a different frame in the window."""
    vals, meas = [], []
    for p in preds:
        if "any_of" in p:
            gr = [formula_rho_atomF(sg, g, m, G)[0] for g in p["any_of"]]
            gr = [x for x in gr if not np.isnan(x)]
            vals.append(max(gr) if gr else np.nan); meas.append(None)
        else:
            r, ok, x = atom_rho(sg, p, m)
            r = np.where(ok, r, np.nan)
            if np.isnan(r).all():
                vals.append(np.nan); meas.append(None); continue
            k = int(np.nanargmin(r) if G else np.nanargmax(r))
            vals.append(float(r[k])); meas.append(x[k])
    obs = [v for v in vals if not np.isnan(v)]
    if not obs:
        return np.nan, meas
    if any(v <= 0 for v in obs):
        return min(obs), meas
    return (min(obs) if len(obs) == len(vals) else np.nan), meas


def _atoms(preds):
    for p in preds:
        if "any_of" in p:
            for g in p["any_of"]:
                yield from _atoms(g)
        else:
            yield p


PT_KP = {"L_wrist": ["L_wr"], "R_wrist": ["R_wr"], "L_hip": ["L_hip"], "R_hip": ["R_hip"], "L_ankle": ["L_an"], "R_ankle": ["R_an"],
         "L_knee": ["L_kn"], "R_knee": ["R_kn"], "nose": ["nose"], "head_back": ["L_ear", "R_ear"], "waist_L": ["L_hip", "L_sh"],
         "waist_R": ["R_hip", "R_sh"], "belly": ["L_sh", "R_sh", "L_hip", "R_hip"]}


def _kps(p):
    s, a = p["signal"], p["args"]
    if s == "elev": return list(SEGS[a[0]])
    if s == "joint": return list(JOINTS[a[0]])
    if s == "between": return list(SEGS[a[0]]) + list(SEGS[a[1]])
    if s == "dist": return PT_KP[a[0]] + PT_KP[a[1]]
    if s == "feet_sep": return ["L_hip", "R_hip", "L_an", "R_an"]
    if s == "shoulder_lift": return ["L_sh", "R_sh"]
    return []


def evaluate(sg, inst, counts):
    win = {c["count"]: (c["beat_time"], c["end"] - c["start"], c["status"]) for c in counts}
    out = []
    for r in inst:
        bt, T, cstat = win[r["count"]]
        w0, w1 = r.get("window_beats", [-0.5, 0.5])
        st, en = bt + w0 * T, bt + w1 * T
        m = (sg.t >= st) & (sg.t < en)
        if GATE and m.any():
            if sg.frontal[m].mean() < 0.5:
                out.append(dict(rule_id=r["rule_id"], count=r["count"], verdict="?", rho=None, why="side_view",
                                facing=round(float(np.mean(sg.facing[m])), 2))); continue
            need = sorted({KP[e] for p in _atoms(r["predicates"]) for e in _kps(p)})
            if need and np.median(sg.S[m][:, need].min(1)) < GATE_VIS:
                out.append(dict(rule_id=r["rule_id"], count=r["count"], verdict="?", rho=None, why="low_visibility")); continue
        if not r["predicates"]:
            out.append(dict(rule_id=r["rule_id"], count=r["count"], verdict="visual", rho=None)); continue
        if cstat == "out_of_video" or m.sum() == 0:
            out.append(dict(rule_id=r["rule_id"], count=r["count"], verdict="?", rho=None, why="out_of_video")); continue
        if ATOM_F:
            rho, meas = formula_rho_atomF(sg, r["predicates"], m, r["temporal"] == "G")
            obs = 1.0 if not np.isnan(rho) else 0.0
            v = "T" if (not np.isnan(rho) and rho > 0) else ("F" if not np.isnan(rho) else "?")
            out.append(dict(rule_id=r["rule_id"], count=r["count"], verdict=v, rho=None if np.isnan(rho) else round(float(rho), 3),
                            observed=obs, measured=[None if x is None else round(float(x), 1) for x in meas]))
            continue
        rr, meas = formula_rho(sg, r["predicates"], m)
        obs = np.mean(~np.isnan(rr))
        if r["temporal"] == "G":
            rho = np.nanmin(rr) if obs > 0 else np.nan
        else:
            rho = np.nanmax(rr) if obs > 0 else np.nan
        if not np.isnan(rho) and rho > 0:
            v = "T"
        elif not np.isnan(rho) and obs >= MIN_OBS:
            v = "F"
        else:
            v = "?"
        k = int(np.nanargmax(rr)) if obs > 0 else None
        out.append(dict(rule_id=r["rule_id"], count=r["count"], verdict=v,
                        rho=None if np.isnan(rho) else round(float(rho), 3), observed=round(float(obs), 2),
                        best_t=None if k is None else round(float(sg.t[m][k]), 3),
                        measured=[None if x is None or k is None else round(float(x[k]), 1) for x in meas]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rules", default="rules/rules_v1.json")
    ap.add_argument("--out", default="outputs/s5a_stl.json")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--align", default="outputs/s3_alignment.json")
    a = ap.parse_args()
    R = json.loads((ROOT / a.rules).read_text())["instances"]
    A = json.loads((ROOT / a.align).read_text())["videos"]
    res = {}
    for v in A:
        if v in a.exclude:
            continue
        sig = load_signals(ROOT / f"outputs/s2_pose/{v}.npz")
        sg = Signals(sig, np.load(ROOT / f"outputs/s2_pose/{v}.npz")["k2d"].astype(float))
        res[v] = evaluate(sg, R, A[v]["counts"])
    (ROOT / a.out).write_text(json.dumps(res, ensure_ascii=False))
    # summaries
    from scipy.stats import spearmanr
    rows = []
    for v, e in res.items():
        n = [x for x in e if x["verdict"] in ("T", "F")]
        pr = np.mean([x["verdict"] == "T" for x in n]); cov = len(n) / sum(x["verdict"] != "visual" for x in e)
        mr = np.mean([np.tanh(x["rho"]) for x in n])
        rows.append((v, grade(v), pr, cov, mr))
    rows.sort(key=lambda r: -r[1])
    for r in rows:
        print(f"{r[0]:12s} teacher {r[1]:3d}  pass {r[2]*100:5.1f}%  coverage {r[3]*100:5.1f}%  mean tanh(rho) {r[4]:+.3f}")
    t = [r[1] for r in rows]
    print("SRCC(teacher, pass rate) =", round(spearmanr(t, [r[2] for r in rows])[0], 3),
          "| SRCC(teacher, mean robustness) =", round(spearmanr(t, [r[4] for r in rows])[0], 3))
    # per-rule pass rate on perfect-score videos
    perfect = [v for v in res if grade(v) == 100]
    by = {}
    for v in perfect:
        for x in res[v]:
            if x["verdict"] in ("T", "F"):
                by.setdefault(x["rule_id"], []).append(x["verdict"] == "T")
    bad = sorted(((k, np.mean(s), len(s)) for k, s in by.items()), key=lambda z: z[1])
    print(f"\nrules failing most on perfect-score videos {perfect}:")
    for k, p, n in bad[:15]:
        print(f"  {k}: pass {p*100:.0f}% of {n}")


if __name__ == "__main__":
    main()
