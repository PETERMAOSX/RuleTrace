"""Rule evaluation on QEVD-FIT-COACH: exercise bouts from coach transitions, repetitions from the periodicity of a driver signal,
rules per exercise; labels = coach feedback inside the bout (form correction / effort prompt / praise).
Usage: python qevd_eval.py <qevd dir> <pose dir> <out.json>"""
import json, os, re, sys
import numpy as np
from scipy.signal import find_peaks
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FD_ROOT", os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/finediving/"))
import dive_eval as E
E.SIGKIND.update(thigh_elev_max="angle", wrist_over_head="ratio", wrist_below_knee="ratio", feet_sep="ratio", trunk_lean="angle", knee_L="angle", knee_R="angle", cross_L="ratio", cross_R="ratio")

Q, PD, OUT = sys.argv[1:4]
RU = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_qevd_v1.json")))["exercises"]
FORM = re.compile(r"wrong (leg|arm)|that's your (right|left)|this is your (right|left)|straight back|focus on|really try|too narrow|deeper|lower|tighten your core|keep your core|core tight|careful|not moving your hands|slow it down|stretch out that|pulling that foot", re.I)
EFFORT = re.compile(r"try harder|more effort|still waiting|where are you|don't stop|still have time|i'm waiting|get moving", re.I)
COUNT = re.compile(r"^\s*\d+\s*$|reps", re.I)
EXN = re.compile(r"(?:Moving on to|First up are|It's time for|Let's do some|Let's get started with)\s+(.+?)[!.]", re.I)
ALIAS = {"good mornings": "good morning beginner", "deltoid stretch": "shoulder gators"}


class Sig2(E.Sig):
    def get(self, name):
        K = self.K
        if name == "thigh_elev_max":                     # thigh angle above horizontal (image y points down), max of both legs
            out = []
            for h, k in ((11, 13), (12, 14)):
                v = K[:, k] - K[:, h]; out.append(np.degrees(np.arcsin(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))))
            return np.fmax(*out), self.ok(11, 13) | self.ok(12, 14)
        if name == "wrist_over_head":                    # min over wrists of (nose_y - wrist_y) / torso; > 0 = above the head
            return np.fmin(K[:, 0, 1] - K[:, 9, 1], K[:, 0, 1] - K[:, 10, 1]) / self.torso, self.ok(0, 9, 10)
        if name == "wrist_below_knee":
            return (np.fmax(K[:, 9, 1], K[:, 10, 1]) - np.fmin(K[:, 13, 1], K[:, 14, 1])) / self.torso, self.ok(9, 10, 13, 14)
        if name == "feet_sep":
            return np.linalg.norm(K[:, 15] - K[:, 16], axis=1) / (np.linalg.norm(K[:, 11] - K[:, 12], axis=1) + 1e-8), self.ok(11, 12, 15, 16)
        if name == "trunk_lean":
            v = self.sh - self.hp
            return np.degrees(np.arccos(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))), self.ok(5, 6, 11, 12)
        if os.environ.get("MIRROR") == "1" and name in ("knee_L", "knee_R", "cross_L", "cross_R"):
            name = {"knee_L": "knee_R", "knee_R": "knee_L", "cross_L": "cross_R", "cross_R": "cross_L"}[name]
        if name in ("knee_L", "knee_R"):
            a, b, c = (11, 13, 15) if name == "knee_L" else (12, 14, 16)
            return E.ang(K[:, a], K[:, b], K[:, c]), self.ok(a, b, c)
        if name in ("cross_L", "cross_R"):               # wrist beyond the body midline towards the other side, in torso units
            mid = (self.sh[:, 0] + self.hp[:, 0]) / 2
            w, s = (9, 5) if name == "cross_L" else (10, 6)
            side = np.sign(K[:, s, 0] - mid)
            return -side * (K[:, w, 0] - mid) / self.torso, self.ok(5, 6, 11, 12, w)
        return super().get(name)


DRIVER = {"wrist_height": lambda K: -(K[:, 9, 1] + K[:, 10, 1]) / 2, "knee_height": lambda K: -np.fmin(K[:, 13, 1], K[:, 14, 1]),
          "ankle_height": lambda K: -np.fmin(K[:, 15, 1], K[:, 16, 1]), "hip_height": lambda K: -(K[:, 11, 1] + K[:, 12, 1]) / 2,
          "shoulder_height": lambda K: -(K[:, 5, 1] + K[:, 6, 1]) / 2}


def reps(sig, ok):
    if ok.sum() < 30: return []
    idx = np.arange(len(sig)); y = np.interp(idx, idx[ok], sig[ok]); y = y - np.convolve(y, np.ones(61) / 61, "same")
    ac = np.correlate(y, y, "full")[len(y) - 1:]; ac /= ac[0] + 1e-9
    pk, _ = find_peaks(ac[8:150]); P = int(pk[np.argmax(ac[8:150][pk])] + 8) if len(pk) else 30
    lows, _ = find_peaks(-y, distance=max(4, int(0.6 * P)))
    return [(a, b) for a, b in zip(lows[:-1], lows[1:]) if b - a <= 3 * P]


S = json.load(open(f"{Q}/samples.json"))["samples"]; res = {}
FBL = json.load(open(f"{Q}/feedback_labels.json")) if os.path.exists(f"{Q}/feedback_labels.json") else None
for s in S:
    vid = s["video_id"]; f = f"{PD}/data__{vid}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); K, Sc = z["k2d"].astype(float), z["score"].astype(float); Sc = E.reject_outliers(K, Sc); n = len(K)
    if os.environ.get("GRAV") == "1":          # QEVD phone videos: many are stored sideways; align image up with the body up (label-free)
        okg = (Sc[:, [5, 6, 15, 16]] > E.THR).all(1); v = (K[okg][:, 5] + K[okg][:, 6]) / 2 - (K[okg][:, 15] + K[okg][:, 16]) / 2
        v = np.median(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8), 0) if okg.sum() > 50 else np.array([0., -1.])
        ag = np.arctan2(v[0], -v[1]); ag = np.radians(90 * round(np.degrees(ag) / 90)); cg, sg_ = np.cos(-ag), np.sin(-ag); Rg = np.array([[cg, -sg_], [sg_, cg]])
        c0 = np.nanmean(K[:, :17].reshape(-1, 2), 0); K = (K - c0) @ Rg.T + c0
    sg = Sig2(K, Sc, np.zeros(n))
    ev = sorted(s["feedback_events"]["detections"], key=lambda d: d["support"][0])
    tr = [(d["support"][0], d["label"]) for d in ev if d["is_transition"]]
    bouts = []
    for i, (t0, lab) in enumerate(tr):
        m = EXN.search(lab)
        if not m: continue
        ex = m.group(1).strip().lower(); ex = ALIAS.get(ex, ex)
        t1 = tr[i + 1][0] if i + 1 < len(tr) else n
        bouts.append((ex, t0, min(t1, n)))
    for j, (ex, t0, t1) in enumerate(bouts):
        fb = [d["label"] for d in ev if not d["is_transition"] and t0 <= d["support"][0] < t1]
        if FBL:
            cats = [FBL.get(x, "other") for x in fb]
            lab = dict(form=cats.count("form_correction"), effort=cats.count("effort"), count=cats.count("count"), praise=cats.count("praise"))
        else:
            lab = dict(form=sum(bool(FORM.search(x)) for x in fb), effort=sum(bool(EFFORT.search(x)) and not FORM.search(x) for x in fb),
                       count=sum(bool(COUNT.search(x)) for x in fb))
            lab["praise"] = len(fb) - lab["form"] - lab["effort"] - lab["count"]
        rec = dict(video=vid, exercise=ex, start=int(t0), end=int(t1), feedback=fb, labels=lab, rules=[])
        if ex in RU and t1 - t0 > 30:
            spec = RU[ex]; W = np.zeros(n, bool); W[t0:t1] = True
            if spec["driver"]:
                d = DRIVER[spec["driver"]](K); ok = W & np.isfinite(d) & (Sc[:, [5, 6, 11, 12]] > E.THR).all(1)
                dd = np.where(W, d, np.nan); R = [(a, b) for a, b in reps(np.where(np.isfinite(dd), dd, 0)[t0:t1], ok[t0:t1])]
                wins = []
                for a, b in R:
                    w = np.zeros(n, bool); w[t0 + a:t0 + b] = True; wins.append(w)
            else:
                wins = [W]
            rec["n_reps"] = len(wins)
            for r in spec["rules"]:
                for k, w in enumerate(wins):
                    e, _ = E.evaluate_rule(sg, r, w); e["rule_id"] = r["rule_id"]; e["rep"] = k; rec["rules"].append(e)
        res[f"{vid}_{j:02d}"] = rec
json.dump(res, open(OUT, "w"), indent=0)
from collections import Counter
print(len(res), "bouts;", Counter(v["exercise"] for v in res.values()).most_common(30))
print("with rules:", sum(1 for v in res.values() if v["rules"]), "form-corrected bouts:", sum(1 for v in res.values() if v["labels"]["form"]))
