import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study"))
from common import grade  # noqa: E402
import json, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "src")
from common import ROOT
from eval_annotations import system, evaluate
v2 = json.loads((ROOT / "annotations/annotations_v2_001.json").read_text())["labels"]
v1 = json.loads((ROOT / "annotations/annotations_v1_001.json").read_text())["labels"]
man = {it["id"]: it for it in json.loads((ROOT / "annotations/manifest_v2.json").read_text())["items"]}
test = {k: v for k, v in v2.items() if man[k]["set"] == "test"}
ov = {k: v for k, v in v2.items() if man[k]["set"] == "overlap_dev"}
print(f"test items {len(test)}: {dict(Counter(x['v'] for x in test.values()))}; overlap {len(ov)}")
fr = defaultdict(list)
for k, x in test.items(): fr[k.split('__')[0]].append(x["v"] == "F")
print("test F-rate per video (teacher score):", {v: f"{sum(x)}/{len(x)}" for v, x in sorted(fr.items(), key=lambda kv: -grade(kv[0]))})
# intra-annotator (test-retest) agreement on overlap items: v1 (no guideline) vs v2 (guideline)
pairs = [(v1[k]["v"], ov[k]["v"]) for k in ov if k in v1]
agree = np.mean([a == b for a, b in pairs])
print(f"test-retest on {len(pairs)} overlap items: agreement {agree*100:.1f}%, transitions {dict(Counter(pairs))}")
# system vs test labels
H = {tuple(k.split("__")): x["v"] for k, x in test.items()}
evaluate("TEST: main (gated, v1.1)", system("outputs/s5a_stl_cal.json", "qwen3.8_v2"), H, True)
