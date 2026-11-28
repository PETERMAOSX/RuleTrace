"""Ablation: replace DTW-refined count windows by the pure music grid (delta = 0)."""
import copy, json
from common import ROOT
A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())
B = copy.deepcopy(A)
for v, d in B["videos"].items():
    for c in d["counts"]:
        sh = -c["delta"]
        c["start"] = round(c["start"] + sh, 3); c["end"] = round(c["end"] + sh, 3); c["beat_time"] = round(c["beat_time"] + sh, 3)
        c["delta"] = 0.0
(ROOT / "outputs/s3_alignment_nodtw.json").write_text(json.dumps(B))
print("written")
