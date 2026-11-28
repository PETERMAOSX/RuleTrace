import json, sys
sys.path.insert(0, "src")
from common import ROOT
from eval_annotations import system, evaluate
from sklearn.metrics import roc_auc_score
A = json.loads((ROOT / "annotations/annotations_v1_001.json").read_text())["labels"]
H = {tuple(k.split("__")): v["v"] for k, v in A.items()}
for name in sys.argv[1:] or ("base", "atomF", "hybrid", "atomF_hybrid", "mb", "mb_atomF"):
    sd = system(f"outputs/_dev_{name}.json", "qwen3.8_v2")
    evaluate(f"DEV {name}", sd, H)
    ks = [k for k in H if k in sd and sd[k][1] is not None]
    print(f"      AUROC(-rho -> human F) {roc_auc_score([H[k]=='F' for k in ks], [-sd[k][1] for k in ks]):.3f}")
