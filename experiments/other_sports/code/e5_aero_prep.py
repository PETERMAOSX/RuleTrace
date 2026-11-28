# CoRe on aerobics: 28 routines (same set as RuleTrace), 103 frames sampled uniformly per routine, LOO folds
import os, sys
sys.path.insert(0, os.path.join(os.environ.get("RULETRACE_REPO", "."), "experiments", "aerobics", "study"))
from common import grade  # noqa: E402
import json, subprocess, os
from pathlib import Path
S = json.load(open(os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_v2/outputs/s6_scores.json")))["scores"]
V = Path(os.environ.get("AQA_DATA", "data"), "GY_DATABASE/videos"); OUT = Path(os.environ.get("AQA_DATA", "data"), "aqa_xds/baselines/aero_frames"); OUT.mkdir(exist_ok=True)
items = []
for i, name in enumerate(sorted(S)):
    score = float(grade(name)); items.append(dict(idx=i, name=name, score=score))
    d = OUT / name; d.mkdir(exist_ok=True)
    if len(list(d.glob("img_*.jpg"))) >= 103: continue
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(V / f"{name}.mp4")], capture_output=True, text=True).stdout)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(V / f"{name}.mp4"), "-vf", f"fps={103.5 / dur},scale=455:256", "-frames:v", "103", str(d / "img_%05d.jpg")], check=True)
    print(name, dur, len(list(d.glob("img_*.jpg"))))
json.dump(items, open(OUT / "list.json", "w"), indent=1)
print(len(items), "routines; score range", min(x["score"] for x in items), max(x["score"] for x in items))
