"""Agreement of MLLM visual verdicts between prompt v1 and v2 (same model, same images, temperature 0)."""
import json, sys
sys.path.insert(0, "src")
from common import ROOT
def load(tag):
    d = {}
    for f in (ROOT / "outputs/s5b" / tag).glob("*/e*.json"):
        for x in json.loads(f.read_text()).get("visual_checks", []):
            if isinstance(x, dict):
                d[(f.parent.name, x.get("rule_id"), x.get("count"))] = x.get("verdict")
    return d
a, b = load("qwen3.8"), load("qwen3.8_v2")
k = [x for x in a if x in b and a[x] in "TF?" and b[x] in "TF?"]
agree = sum(a[x] == b[x] for x in k) / len(k)
labs = ["T", "F", "?"]
pa = {l: sum(a[x] == l for x in k) / len(k) for l in labs}; pb = {l: sum(b[x] == l for x in k) / len(k) for l in labs}
pe = sum(pa[l] * pb[l] for l in labs); kappa = (agree - pe) / (1 - pe)
from collections import Counter
print(f"n={len(k)} raw agreement {agree*100:.1f}%  Cohen kappa {kappa:.2f}")
print("transitions v1->v2:", dict(Counter((a[x], b[x]) for x in k)))
# per rule
byr = Counter(); flip = Counter()
for x in k:
    byr[x[1]] += 1; flip[x[1]] += a[x] != b[x]
print("flip rate by rule:", {r: f"{flip[r]}/{byr[r]}" for r in sorted(byr)})
