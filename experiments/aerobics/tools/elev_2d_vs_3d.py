"""On the exemplar, compare elevation-angle error to the rule target using 3D (depth-scaled) vs 2D image coordinates."""
import json, sys, numpy as np
sys.path.insert(0, "src")
from common import ROOT
from posefeat import load_signals
from s5_stl import Signals, SEGS, KP

V = sys.argv[1] if len(sys.argv) > 1 else "R05"
R = json.load(open("rules/rules_v1.json"))["instances"]
cs = {c["count"]: c for c in json.load(open("outputs/s3_alignment.json"))["videos"][V]["counts"]}
sig = load_signals(ROOT / f"outputs/s2_pose/{V}.npz")
d = np.load(ROOT / f"outputs/s2_pose/{V}.npz"); k2 = d["k2d"][:, :17].astype(float); k2[..., 1] *= -1
sg = Signals(sig)
print("zscale", round(sig["zscale"], 1), "bone CV", round(sig["bone_cv"], 3))
def elev(P, seg):
    a, b = KP[SEGS[seg][0]], KP[SEGS[seg][1]]; v = P[:, b] - P[:, a]
    return np.degrees(np.arcsin(np.clip(v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-8), -1, 1)))
def atoms(preds):
    for p in preds:
        if "any_of" in p:
            continue
        if p["signal"] == "elev" and p["op"] == "approx":
            yield p
e3, e2, e0 = [], [], []
P0 = sig["P"].copy(); P0[..., 2] = 0  # 3D model x,y only (no depth)
for x in R:
    c = cs[x["count"]]
    if c["status"] == "out_of_video": continue
    T = c["end"] - c["start"]; m = (sg.t >= c["beat_time"] - T / 2) & (sg.t < c["beat_time"] + T / 2)
    for p in atoms(x["predicates"]):
        for arr, P in ((e3, sig["P"]), (e2, k2), (e0, P0)):
            val = elev(P, p["args"][0])[m]
            arr.append(np.min(np.abs(val - p["value"])))  # best frame in window (F semantics)
for name, arr in (("3D depth-scaled", e3), ("3D model xy only", e0), ("2D image", e2)):
    arr = np.array(arr)
    print(f"{name:18s} n={len(arr)} median |err| {np.median(arr):5.1f}°  within 15°: {np.mean(arr <= 15)*100:4.0f}%  within 20°: {np.mean(arr <= 20)*100:4.0f}%")
