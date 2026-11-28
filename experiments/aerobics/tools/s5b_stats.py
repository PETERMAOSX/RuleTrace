"""Coverage/consistency of MLLM outputs: are all failed STL checks given feedback? are visual checks answered?"""
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
from common import ROOT
STL = json.load(open("outputs/s5a_stl_cal.json"))
need_fb = need_vis = got_fb = got_vis = 0; vis_dist = {}
for vdir in sorted((ROOT / "outputs/s5b/qwen3.8_v2").iterdir()):
    v = vdir.name
    if v not in STL: continue
    fails = {(e["rule_id"], e["count"]) for e in STL[v] if e["verdict"] == "F"}
    visn = {(e["rule_id"], e["count"]) for e in STL[v] if e["verdict"] == "visual"}
    fb, vc = set(), {}
    for f in vdir.glob("e*.json"):
        d = json.loads(f.read_text())
        for x in d.get("feedback", []):
            if isinstance(x, dict): fb.add((x.get("rule_id"), x.get("count")))
        for x in d.get("visual_checks", []):
            if isinstance(x, dict): vc[(x.get("rule_id"), x.get("count"))] = x.get("verdict")
    need_fb += len(fails); got_fb += len(fails & fb); need_vis += len(visn); got_vis += len(visn & set(vc))
    for k in visn:
        vis_dist[vc.get(k, "missing")] = vis_dist.get(vc.get(k, "missing"), 0) + 1
print(f"feedback coverage for failed checks: {got_fb}/{need_fb} = {got_fb/need_fb*100:.1f}%")
print(f"visual checks answered: {got_vis}/{need_vis} = {got_vis/max(need_vis,1)*100:.1f}%  verdicts {vis_dist}")
