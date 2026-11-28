import json, sys, random
sys.path.insert(0, "src")
from common import ROOT
from eval_annotations import system
A = json.loads((ROOT / "annotations/annotations_v1_001.json").read_text())["labels"]
M = {it["id"]: it for it in json.loads((ROOT / "outputs/annot_kit/manifest.json").read_text())["items"]}
sd = system("outputs/s5a_stl_cal.json", "qwen3.8_v2")
dis = sorted(k for k, v in A.items() if v["v"] == "T" and sd.get(tuple(k.split("__")), ("?",))[0] == "F")
random.seed(7); pick = random.sample(dis, 20)
for i, k in enumerate(pick):
    print(f"{i:02d} {k} | {M[k]['text'][:40]} | 具体:{M[k].get('hint','')[:90]}")
open("/tmp/pick.txt", "w").write("\n".join(pick))
