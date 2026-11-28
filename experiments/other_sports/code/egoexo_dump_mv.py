"""EgoExo-Fitness, multi-view: each signal at each frame is read from the exocentric view in which the limb segments it
depends on are least foreshortened (projected length relative to that segment's 95th percentile in the same view and
instance), among views where those joints are confidently detected. No labels are used.
Usage: python egoexo_dump_mv.py <judgement.json> <pose dir> <out.npz> [meta_records.json]  (also writes <out>_meta.json)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FD_ROOT", os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/finediving/"))
import dive_eval as E
JF, PD, OUT = sys.argv[1:4]
ACTOR = {}
if len(sys.argv) > 4:                     # meta_records.json -> participant of each record (used for the train/test split)
    for r in json.load(open(sys.argv[4]))["records"]:
        rec = next(iter(r["frames"].values()))["path"].rstrip("/").split("/")[-2]; ACTOR[rec] = r["original_actor"].split("-", 1)[-1]
GRAV = os.environ.get("GRAV", "0") == "1"
SIGS = ["knee_min", "knee_max", "hip_min", "hip_max", "body_line", "elbow_min", "elbow_max", "trunk_lean", "thigh_elev_max", "feet_sep",
        "hands_sep", "wrist_over_head", "wrist_over_head_max", "wrist_to_hip", "elbow_to_ground_gap", "head_tilt", "elbow_knee_dist"]


UPROT = {}
def gravity_align(f, z):
    """Side cameras in EgoExo-Fitness are mounted sideways (image rotated ~90 deg). Estimate the image 'up' direction of a
    camera from the median shoulder-above-ankle vector over the whole recording (performers stand most of the time; no
    labels used) and return a rotation that maps it to image up, so gravity-referenced signals (trunk lean, thigh
    elevation, hands over head) are measured against the floor. Joint angles and distances are unaffected."""
    if f not in UPROT:
        K, S = z["k2d"].astype(float), z["score"].astype(float); ok = (S[:, [5, 6, 15, 16]] > E.THR).all(1)
        v = ((K[ok][:, 5] + K[ok][:, 6]) / 2 - (K[ok][:, 15] + K[ok][:, 16]) / 2)
        v = np.median(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8), 0) if ok.sum() > 50 else np.array([0., -1.])
        a = np.arctan2(v[0], -v[1])                        # angle of v from image up (0, -1)
        c, s = np.cos(-a), np.sin(-a); UPROT[f] = (np.array([[c, -s], [s, c]]), float(np.degrees(a)))
    return UPROT[f]


class Sig5(E.Sig):
    def get(self, name):
        K = self.K
        if name == "elbow_max":
            l, r = E.ang(K[:, 5], K[:, 7], K[:, 9]), E.ang(K[:, 6], K[:, 8], K[:, 10]); ol, orr = self.ok(5, 7, 9), self.ok(6, 8, 10)
            return np.fmax(np.where(ol, l, np.nan), np.where(orr, r, np.nan)), ol | orr
        if name == "trunk_lean":            # 0 = trunk upright, 90 = horizontal
            v = self.sh - self.hp
            return np.degrees(np.arccos(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))), self.ok(5, 6, 11, 12)
        if name == "thigh_elev_max":        # thigh elevation above horizontal, higher leg (-90 hanging, 0 horizontal)
            out = []
            for h, k in ((11, 13), (12, 14)):
                v = K[:, k] - K[:, h]; out.append(np.degrees(np.arcsin(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))))
            return np.fmax(*out), self.ok(11, 13) | self.ok(12, 14)
        if name == "feet_sep":
            return np.linalg.norm(K[:, 15] - K[:, 16], axis=1) / (np.linalg.norm(K[:, 11] - K[:, 12], axis=1) + 1e-8), self.ok(11, 12, 15, 16)
        if name == "hands_sep":
            return np.linalg.norm(K[:, 9] - K[:, 10], axis=1) / (np.linalg.norm(K[:, 5] - K[:, 6], axis=1) + 1e-8), self.ok(5, 6, 9, 10)
        if name in ("wrist_over_head", "wrist_over_head_max"):   # both wrists (min) / either wrist (max) above the nose, torso units
            f = np.fmin if name == "wrist_over_head" else np.fmax
            return f(K[:, 0, 1] - K[:, 9, 1], K[:, 0, 1] - K[:, 10, 1]) / self.torso, self.ok(0, 9, 10)
        if name == "wrist_to_hip":
            return np.fmax(np.linalg.norm(K[:, 9] - K[:, 11], axis=1), np.linalg.norm(K[:, 10] - K[:, 12], axis=1)) / self.torso, self.ok(9, 10, 11, 12)
        if name == "elbow_to_ground_gap":
            return ((K[:, 7, 1] + K[:, 8, 1]) / 2 - self.sh[:, 1]) / self.torso, self.ok(5, 6, 7, 8)
        if name == "head_tilt":
            v1 = K[:, 0] - self.sh; v2 = self.sh - self.hp
            cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8)
            return np.degrees(np.arccos(np.clip(cos, -1, 1))), self.ok(0, 5, 6, 11, 12)
        if name == "elbow_knee_dist":       # closest elbow-knee pair, torso units
            d = [np.where(self.ok(e, k), np.linalg.norm(K[:, e] - K[:, k], axis=1), np.nan) for e in (7, 8) for k in (13, 14)]
            d = np.stack(d); o = ~np.isnan(d).all(0)
            return np.where(o, np.nanmin(np.where(np.isnan(d), np.inf, d), 0), np.nan) / self.torso, o
        return super().get(name)



SEG = {"knee_min": [(11, 13), (13, 15), (12, 14), (14, 16)], "knee_max": [(11, 13), (13, 15), (12, 14), (14, 16)],
       "hip_min": [(5, 11), (11, 13), (6, 12), (12, 14)], "hip_max": [(5, 11), (11, 13), (6, 12), (12, 14)],
       "body_line": [(5, 11), (11, 15), (6, 12), (12, 16)], "elbow_min": [(5, 7), (7, 9), (6, 8), (8, 10)], "elbow_max": [(5, 7), (7, 9), (6, 8), (8, 10)],
       "trunk_lean": [(5, 11), (6, 12)], "thigh_elev_max": [(11, 13), (12, 14)], "head_tilt": [(0, 5), (5, 11)],
       "feet_sep": [(11, 12)], "hands_sep": [(5, 6)], "wrist_over_head": [(5, 11), (6, 12)], "wrist_over_head_max": [(5, 11), (6, 12)],
       "wrist_to_hip": [(5, 11), (6, 12)], "elbow_to_ground_gap": [(5, 11), (6, 12)], "elbow_knee_dist": [(5, 11), (6, 12)]}


def unforeshortened(K, S, segs):
    """per frame: mean over segments of projected length / its 95th percentile in this view (1 = seen at full length)"""
    vals = []
    for a, b in segs:
        L = np.linalg.norm(K[:, a] - K[:, b], axis=1); ok = (S[:, a] > E.THR) & (S[:, b] > E.THR)
        ref = np.nanpercentile(np.where(ok, L, np.nan), 95) if ok.sum() > 5 else np.nan
        vals.append(np.where(ok, L / (ref + 1e-8), np.nan))
    return np.nanmean(np.stack(vals), 0)


J = json.load(open(JF)); meta, series = {}, {}
for key, v in J.items():
    rec = v["frame_root"].rstrip("/").split("/")[-1]; st, ed = v["st_ed_frame"]; V = {}
    for view in ("exo_l", "exo_m", "exo_r"):
        f = f"{PD}/{rec}__{view}.npz"
        if not os.path.exists(f): continue
        z = np.load(f); fn = z["fnum"]; m = (fn >= st) & (fn <= ed)
        if m.sum() < 10: continue
        K, S = z["k2d"][m].astype(float), z["score"][m].astype(float); S = E.reject_outliers(K, S)
        if GRAV: R, _ = gravity_align(f, z); c0 = np.nanmean(K[:, :17].reshape(-1, 2), 0); K = (K - c0) @ R.T + c0
        V[view] = (fn[m], K, S)
    if not V: continue
    common = sorted(set.intersection(*[set(x[0].tolist()) for x in V.values()])); n = len(common)
    if n < 10: continue
    X = np.full((len(SIGS), n), np.nan, np.float32); pick = np.zeros((len(SIGS), 3))
    per = {}
    for view, (fn, K, S) in V.items():
        idx = np.searchsorted(fn, common); K, S = K[idx], S[idx]; sg = Sig5(K, S, np.zeros(n)); per[view] = (sg, K, S)
    MODE = os.environ.get("MV_MODE", "frame")       # frame: per-frame view choice; instance: one view per signal for the whole instance
    for j, s in enumerate(SIGS):
        best_q = np.full(n, -np.inf)
        if MODE == "instance":
            qs = []
            for view, (sg, K, S) in per.items():
                x, ok = sg.get(s); q = unforeshortened(K, S, SEG[s]); qs.append(np.nanmedian(np.where(ok & ~np.isnan(x), q, np.nan)) if (ok & ~np.isnan(x)).sum() > 5 else -np.inf)
            vb = int(np.nanargmax(np.nan_to_num(qs, nan=-np.inf))); sg, K, S = list(per.values())[vb]; x, ok = sg.get(s)
            X[j] = np.where(ok, x, np.nan); pick[j, vb] = n; continue
        for vi, (view, (sg, K, S)) in enumerate(per.items()):
            x, ok = sg.get(s); q = unforeshortened(K, S, SEG[s]); q = np.where(ok & ~np.isnan(x) & ~np.isnan(q), q, -np.inf)
            better = q > best_q; X[j] = np.where(better, x, X[j]); best_q = np.where(better, q, best_q); pick[j, vi] += better.sum()
    series[key] = X
    meta[key] = dict(rec=rec, actor=ACTOR.get(rec, rec), frame_root=v["frame_root"], st_ed=[int(st), int(ed)], action=v["annotations"][0]["action_name"],
                     view="fused", views=list(per), pick=(pick / max(n, 1)).round(2).tolist(),
                     ann=[dict(kpv=[x[1] == "True" for x in a["key_point_verification"]], score=a["action_quality_score"]) for a in v["annotations"]])
np.savez_compressed(OUT, **{k.replace("/", "|"): x for k, x in series.items()})
json.dump(dict(sigs=SIGS, meta=meta), open(OUT.replace(".npz", "_meta.json"), "w"))
print(len(meta), "instances dumped (multi-view)")
