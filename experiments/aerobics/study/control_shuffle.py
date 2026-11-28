"""Control: permute the predicate sets of the audited rules across rule instances (timing kept, content shuffled).
If teacher correlation survives, the ranking reflects generic pose quality rather than the rule content."""
import json, sys, numpy as np
from common import ROOT
seed = int(sys.argv[1]); R = json.loads((ROOT / "rules/rules_v1.json").read_text())
I = [x for x in R["instances"] if x["predicates"]]
perm = np.random.default_rng(seed).permutation(len(I)); P = [I[i]["predicates"] for i in perm]
for x, p in zip(I, P):
    x["predicates"] = p
(ROOT / f"rules/_shuf{seed}.json").write_text(json.dumps(R, ensure_ascii=False))
