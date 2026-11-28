"""EgoExo-Fitness: evaluate MLLM-compiled key-point rules against per-key-point human verification and quality scores.
Usage: python egoexo_eval.py <judgement.json> <compiled rules.json> <pose dir> <out.json>"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FD_ROOT", os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/finediving/"))
import dive_eval as E
JF, RF, PD, OUT = sys.argv[1:5]
E.SIGKIND.update(knee_max="angle", hip_max="angle", elbow_max="angle", trunk_lean="angle", thigh_elev_max="angle", feet_sep="ratio", hands_sep="ratio",
                 wrist_over_head="ratio", wrist_to_hip="ratio", elbow_to_ground_gap="ratio", head_tilt="angle")


class Sig4(E.Sig):
    def get(self, name):
        K = self.K
        if name == "elbow_max":
            l, r = E.ang(K[:, 5], K[:, 7], K[:, 9]), E.ang(K[:, 6], K[:, 8], K[:, 10])
            ol, orr = self.ok(5, 7, 9), self.ok(6, 8, 10)
            return np.fmax(np.where(ol, l, np.nan), np.where(orr, r, np.nan)), ol | orr
        if name == "trunk_lean":
            v = self.sh - self.hp
            return np.degrees(np.arccos(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))), self.ok(5, 6, 11, 12)
        if name == "thigh_elev_max":
            out = []
            for h, k in ((11, 13), (12, 14)):
                v = K[:, k] - K[:, h]; out.append(np.degrees(np.arcsin(np.clip(-v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1))))
            return np.fmax(*out), self.ok(11, 13) | self.ok(12, 14)
        if name == "feet_sep":
            return np.linalg.norm(K[:, 15] - K[:, 16], axis=1) / (np.linalg.norm(K[:, 11] - K[:, 12], axis=1) + 1e-8), self.ok(11, 12, 15, 16)
        if name == "hands_sep":
            return np.linalg.norm(K[:, 9] - K[:, 10], axis=1) / (np.linalg.norm(K[:, 5] - K[:, 6], axis=1) + 1e-8), self.ok(5, 6, 9, 10)
        if name == "wrist_over_head":
            return np.fmin(K[:, 0, 1] - K[:, 9, 1], K[:, 0, 1] - K[:, 10, 1]) / self.torso, self.ok(0, 9, 10)
        if name == "wrist_to_hip":
            return np.fmax(np.linalg.norm(K[:, 9] - K[:, 11], axis=1), np.linalg.norm(K[:, 10] - K[:, 12], axis=1)) / self.torso, self.ok(9, 10, 11, 12)
        if name == "elbow_to_ground_gap":
            return ((K[:, 7, 1] + K[:, 8, 1]) / 2 - self.sh[:, 1]) / self.torso, self.ok(5, 6, 7, 8)
        if name == "head_tilt":
            neck = self.sh; v1 = K[:, 0] - neck; v2 = self.sh - self.hp
            cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8)
            return np.degrees(np.arccos(np.clip(cos, -1, 1))), self.ok(0, 5, 6, 11, 12)
        return super().get(name)


J = json.load(open(JF)); RU = json.load(open(RF)); res = {}; cache = {}
for key, v in J.items():
    rec = v["frame_root"].rstrip("/").split("/")[-1]; st, ed = v["st_ed_frame"]
    act = v["annotations"][0]["action_name"]
    if act not in RU: continue
    best = None
    for view in ("exo_l", "exo_m", "exo_r"):
        f = f"{PD}/{rec}__{view}.npz"
        if not os.path.exists(f): continue
        if f not in cache:
            z = np.load(f); cache.clear(); cache[f] = (z["k2d"].astype(float), z["score"].astype(float), z["fnum"])
        K, S, fn = cache[f]; m = (fn >= st) & (fn <= ed)
        if m.sum() < 10: continue
        q = float(np.median(S[m][:, [5, 6, 11, 12]].min(1)))
        if best is None or q > best[0]: best = (q, view, K[m], S[m])
    if best is None: continue
    q, view, K, S = best; S = E.reject_outliers(K, S); n = len(K)
    sg = Sig4(K, S, np.zeros(n)); W = np.ones(n, bool)
    items = RU[act]["items"]; out = []
    for i, it in enumerate(items):
        ps = [p for p in it.get("predicates") or [] if isinstance(p, dict) and p.get("signal") in E.SIGKIND and p.get("op") in ("ge", "le")]
        if not ps:
            out.append(dict(kp=i, verdict="visual", rho=None)); continue
        e, _ = E.evaluate_rule(sg, dict(predicates=ps, temporal=it.get("temporal", "F") if it.get("temporal") in ("F", "G") else "F"), W)
        e["kp"] = i; out.append(e)
    ann = [dict(kpv=[x[1] == "True" for x in a["key_point_verification"]], score=a["action_quality_score"]) for a in v["annotations"]]
    res[key] = dict(action=act, view=view, vis=q, n=n, rules=out, ann=ann)
json.dump(res, open(OUT, "w"))
print(len(res), "instances evaluated")
