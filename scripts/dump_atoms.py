"""Prepare DRS training data from graded recordings of one choreography.

    python scripts/dump_atoms.py --pack packs/my_routine --grades grades.csv --out runs/atoms.pkl
    python -m ruletrace.drs.train runs/atoms.pkl packs/my_routine/drs.json
    # then add  "drs": "drs.json"  to the pack's "files"

grades.csv: two columns `video,grade` (paths relative to the csv). Videos are analysed once (no GIFs); their pose and
alignment stay under runs/ (keep that folder private: it holds learner data).
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruletrace import stl  # noqa: E402
from ruletrace.drs.atoms import routine_record  # noqa: E402
from ruletrace.pack import Pack  # noqa: E402
from ruletrace.pipeline import analyze  # noqa: E402
from ruletrace.signals import load_signals  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True); ap.add_argument("--grades", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="runs/drs"); ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    pack = Pack(a.pack); base = Path(a.grades).parent; videos = {}
    for i, row in enumerate(csv.DictReader(open(a.grades, encoding="utf-8"))):
        vid = base / row["video"]; key = f"v{i:03d}"; job = Path(a.runs) / key
        if not (job / "result.json").exists():
            analyze(vid, pack, job, name=key, make_gifs=False, stride=a.stride)
        rec = json.loads((job / "result.json").read_text())
        npz = job / "work" / "pose.npz"
        sg = stl.Signals(load_signals(npz), np.load(npz)["k2d"].astype(float), hybrid=pack.hybrid, gate=pack.gate)
        fc = [np.nan if x is None else x for x in rec["form_per_count"]]
        videos[key] = routine_record(sg, pack.rules, rec["stl"], rec["alignment"]["counts"], fc, pack.period, float(row["grade"]))
        print(key, row["video"], row["grade"], len(videos[key]["inst"]), "instances", flush=True)
    pickle.dump(dict(signals=stl.SIGNAL_ORDER, scale=[stl.SCALE[s] for s in stl.SIGNAL_ORDER], videos=videos), open(a.out, "wb"))


if __name__ == "__main__":
    main()
