"""Symlink the annotated-window frames (stride 2) of the sideways EgoExo cameras and write the upright-rotation map
from the label-free gravity estimate. Usage: python prep_ego_up.py"""
import json, os, glob, sys
import numpy as np
X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds"); sys.path.insert(0, X + "/code"); os.environ.setdefault("FD_ROOT", X + "/data/finediving/")
import dive_eval as E
src = open(X + "/code/egoexo_dump.py").read(); exec(src[src.index("UPROT = {}"):src.index("class Sig5")])
J = json.load(open(X + "/data/egoexo/raw_annotations/interpretable_action_judgement.json"))
win = {}
for v in J.values():
    rec = v["frame_root"].rstrip("/").split("/")[-1]; win.setdefault(rec, []).append(tuple(v["st_ed_frame"]))
OUT = X + "/data/egoexo/side_up"; rot, lst = {}, []
for rec, ws in sorted(win.items()):
    for view in ("exo_l", "exo_r"):
        f = f"{X}/pose_egoexo/{rec}__{view}.npz"
        if not os.path.exists(f): continue
        a = gravity_align(f, np.load(f))[1]; r = int(90 * round(a / 90))
        if r not in (90, -90): continue
        d = f"{OUT}/{rec}/{view}"; os.makedirs(d, exist_ok=True)
        for st, ed in ws:
            for t in range(st, ed + 1, 2):
                s = f"{X}/data/egoexo/frames/{rec}/{view}/frame_{t:010d}.jpg"
                if os.path.exists(s) and not os.path.exists(f"{d}/frame_{t:010d}.jpg"): os.symlink(s, f"{d}/frame_{t:010d}.jpg")
        rot[f"{rec}__{view}"] = r; lst.append(d)
json.dump(rot, open(X + "/ego_rotmap.json", "w")); open(X + "/list_ego_up.txt", "w").write("\n".join(lst) + "\n")
print(len(lst), "views;", sum(len(os.listdir(d)) for d in lst), "frames;", {r: sum(1 for x in rot.values() if x == r) for r in (90, -90)})
