"""EgoExo-Fitness: dump per-frame pose signals of every annotated instance (best exo view) so that any rule set
(compiled, audited, calibrated) can be evaluated offline with identical semantics.
Usage: python egoexo_dump.py <judgement.json> <pose dir> <out.npz> [meta_records.json]  (also writes <out>_meta.json)"""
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


J = json.load(open(JF)); meta, series, cache = {}, {}, {}
for key, v in J.items():
    rec = v["frame_root"].rstrip("/").split("/")[-1]; st, ed = v["st_ed_frame"]
    best = None
    for view in ("exo_l", "exo_m", "exo_r"):
        f = f"{PD}/{rec}__{view}.npz"
        if not os.path.exists(f): continue
        if f not in cache:
            z = np.load(f); cache.clear(); R, _ = gravity_align(f, z) if GRAV else (np.eye(2), 0)
            K0 = z["k2d"].astype(float); c0 = np.nanmean(K0[:, :17].reshape(-1, 2), 0); cache[f] = ((K0 - c0) @ R.T + c0, z["score"].astype(float), z["fnum"])
        K, S, fn = cache[f]; m = (fn >= st) & (fn <= ed)
        if m.sum() < 10: continue
        q = float(np.median(S[m][:, [5, 6, 11, 12]].min(1)))
        if best is None or q > best[0]: best = (q, view, K[m], S[m])
    if best is None: continue
    q, view, K, S = best; S = E.reject_outliers(K, S); sg = Sig5(K, S, np.zeros(len(K)))
    X = np.full((len(SIGS), len(K)), np.nan, np.float32)
    for j, s in enumerate(SIGS):
        x, ok = sg.get(s); X[j] = np.where(ok, x, np.nan)
    series[key] = X
    meta[key] = dict(rec=rec, actor=ACTOR.get(rec, rec), frame_root=v["frame_root"], st_ed=[int(st), int(ed)], action=v["annotations"][0]["action_name"], view=view, vis=q,
                     ann=[dict(kpv=[x[1] == "True" for x in a["key_point_verification"]], score=a["action_quality_score"]) for a in v["annotations"]])
np.savez_compressed(OUT, **{k.replace("/", "|"): x for k, x in series.items()})
json.dump(dict(sigs=SIGS, meta=meta), open(OUT.replace(".npz", "_meta.json"), "w"))
print(len(meta), "instances dumped")
