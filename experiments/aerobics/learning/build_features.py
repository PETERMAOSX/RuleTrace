"""Compute features for every unique routine with the deployed (demo) pipeline stages on the study's pose files.
Output: learn/features.json  {video: {teacher, features}}"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study"))
from common import grade  # noqa: E402
import json, sys
from pathlib import Path
import numpy as np
import pipeline as P
from common import ROOT, DUPS
import s5_stl as S5
from features import extract

OUT = Path(__file__).resolve().parent / "learn"; OUT.mkdir(exist_ok=True)
I = json.loads((ROOT / "outputs/s2_interval.json").read_text())
R = json.loads((ROOT / "rules/rules_v1_cal.json").read_text())["instances"]
res = {}
for v, info in sorted(I["videos"].items()):
    if v in DUPS or v == P.EX:
        continue
    npz = ROOT / f"outputs/s2_pose/{v}.npz"
    off = info["routine_start"] - I["routine_start_ref"]
    A, sig = P.align(npz, off, info["duration"])
    sg = S5.Signals(sig, np.load(npz)["k2d"].astype(float))
    stl = S5.evaluate(sg, R, A["counts"])
    form, fc = P.form_vs_exemplar(sig, A["counts"], A["T"])
    f = extract(stl, R, A["counts"], [None if np.isnan(x) else float(x) for x in fc], A["T"])
    res[v] = dict(teacher=grade(v), features=f)
    print(v, res[v]["teacher"], {k: round(x, 3) for k, x in f.items() if k in ("rule_soft", "rhythm_hard", "form")}, flush=True)
(OUT / "features.json").write_text(json.dumps(res, indent=1))
