import json, numpy as np, collections, sys
from scipy.stats import spearmanr
EV = json.load(open(sys.argv[1]))
by = collections.defaultdict(list)
for k, v in EV.items():
    for r in v["rules"]: by[r["rule_id"]].append((r.get("rho"), r.get("verdict"), r.get("why"), r.get("observed"), v["judge_mean"]))
print("rule n  abst%  why               T%    rho_vs_judge(n)")
for rid in sorted(by, key=lambda x: int(x[1:])):
    L = by[rid]; n = len(L); ab = [x for x in L if x[0] is None]; w = collections.Counter(x[2] for x in ab).most_common(2)
    m = [(x[0], x[4]) for x in L if x[0] is not None]; T = np.mean([x[1] == "T" for x in L if x[0] is not None]) if m else 0
    r = spearmanr(*zip(*m))[0] if len(m) > 10 else float("nan")
    print(f"{rid:4s} {n:4d} {100*len(ab)/n:5.1f}  {str(w):30s} {100*T:5.1f}  {r:+.3f}({len(m)})")
