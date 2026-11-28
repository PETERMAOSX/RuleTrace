import json, glob, os, numpy as np
X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds")
print("N | TSA last | TSA best | RT n_eff | RT exec | RT total")
for n in (25, 50, 100, 200):
    tl, tb, re_, rt, ne = [], [], [], [], []
    for s in (0, 1, 2):
        f = f"{X}/baselines/FineDiving_fs/exp/TSA/FineDiving/n{n}_s{s}/evals.jsonl"
        if os.path.exists(f):
            E = [json.loads(l) for l in open(f)]
            if E and E[-1]["epoch"] >= (99 if n >= 100 else 199): tl.append(E[-1]["rho"]); tb.append(max(e["rho"] for e in E))
        g = f"{X}/e7/res/fd_n{n}_s{s}.json"
        if os.path.exists(g):
            d = json.load(open(g)); re_.append(d["test"]["rho"]); rt.append(d["total"]["rho"]); ne.append(d["n_train"])
    m = lambda a: "%.2f±%.2f (%d)" % (np.mean(a), np.std(a), len(a)) if a else "-"
    print(n, "|", m(tl), "|", m(tb), "|", ne, "|", m(re_), "|", m(rt))
