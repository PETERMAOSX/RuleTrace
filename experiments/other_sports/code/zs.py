import json, sys, numpy as np
from scipy.stats import spearmanr
sig=lambda x:1/(1+np.exp(-x)); ids=["D%d"%i for i in range(1,13)]
for f in sys.argv[1:]:
    R=json.load(open(f)); ks=sorted(R); y=np.array([R[k]["judge_mean"] for k in ks]); M=np.full((len(ks),12),np.nan)
    for i,k in enumerate(ks):
        for r in R[k]["rules"]:
            if r["verdict"] in ("T","F") and r["rho"] is not None: M[i,ids.index(r["rule_id"])]=r["rho"]
    zs=np.nanmean(sig(M/.5),1); po=np.nanmean(sig(M[:,:11]/.5),1); o=~np.isnan(po)
    pr=" ".join("%s:%.2f/%.2f/%.2f"%(r,np.mean(~np.isnan(M[:,j])),np.nanmean(M[:,j]>0) if (~np.isnan(M[:,j])).any() else -1,spearmanr(y[~np.isnan(M[:,j])],M[~np.isnan(M[:,j]),j])[0] if (~np.isnan(M[:,j])).sum()>10 else np.nan) for j,r in enumerate(ids))
    print(f.split("/")[-1], "all %.3f"%spearmanr(y,zs)[0], "pose-only %.3f (n=%d)"%(spearmanr(y[o],po[o])[0],o.sum()), "cov %.2f"%np.mean(~np.isnan(M[:,:11])))
    print("   ",pr)
