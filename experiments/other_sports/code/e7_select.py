"""E7 variant selection on the FineDiving TRAIN split only: zero-shot score = mean sigmoid(rho/0.5) over decided rules;
criterion = Spearman with the judges' mean on train; also reports coverage (share of rule instances decided)."""
import json, sys, numpy as np
from scipy.stats import spearmanr
for f in sys.argv[1:]:
    EV = json.load(open(f)); s, y, dec, tot = [], [], 0, 0
    pre = {"D8", "D9", "D10", "D11"}; dpre = tpre = 0
    for k, v in EV.items():
        r = [x["rho"] for x in v["rules"] if x.get("rho") is not None and x["rule_id"] != "D12"]
        tot += sum(x["rule_id"] != "D12" for x in v["rules"]); dec += len(r)
        tpre += sum(x["rule_id"] in pre for x in v["rules"]); dpre += sum(x["rule_id"] in pre and x.get("rho") is not None for x in v["rules"])
        if r: s.append(np.mean(1 / (1 + np.exp(-np.array(r) / 0.5)))); y.append(v["judge_mean"])
    print("%-40s n=%d coverage=%.2f pre_entry_cov=%.2f rho_train=%.3f" % (f.split("/")[-1], len(s), dec / tot, dpre / max(tpre, 1), spearmanr(s, y)[0]))
