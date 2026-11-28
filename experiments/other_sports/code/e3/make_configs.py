"""Write the E3 configs (run on the compute server, after the dumps)."""
import json, os
from scipy.io import loadmat
X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds"); C = X + "/e3/cfg"; os.makedirs(C, exist_ok=True)
DIVE = {"D1": "takeoff", "D2": "position", "D3": "position", "D4": "position", "D5": "position", "D6": "legs", "D7": "legs", "D8": "entry_body", "D9": "entry_body",
        "D10": "entry_arms", "D11": "entry_arms", "D12": "splash"}
def w(n, d): json.dump(d, open(f"{C}/{n}.json", "w"), indent=1)
w("finediving", dict(name="FineDiving", parts=[dict(dump=f"{X}/e3/fd_train.json.gz", ev=f"{X}/e3/ev_fd_train.json", split="train"),
                                              dict(dump=f"{X}/e3/fd_test.json.gz", ev=f"{X}/e3/ev_fd_test.json", split="test")],
                     fields=["judge_mean", "score", "dd"], target="judge_mean", compose="dd_x", total_field="score", groups=DIVE))
w("mtlaqa", dict(name="MTL-AQA", parts=[dict(dump=f"{X}/e3/mtl.json.gz", ev=f"{X}/e3/ev_mtl.json")], fields=["exe", "final", "dd", "test"],
                 target="exe", compose="dd_x", total_field="final", groups={k: v for k, v in DIVE.items() if k not in ("D10", "D11", "D12")}))
te = set()
L = [v for k, v in loadmat(f"{X}/data/aqa7/AQA-7/Split_4/split_4_test_list.mat").items() if not k.startswith("__")][0]
CLS = {1: "diving", 2: "gym_vault"}
for c, i, s in L:
    if int(c) in CLS: te.add(f"{CLS[int(c)]}__{int(i):03d}")
A7 = json.load(open(f"{X}/code/rules_aqa7_v1.json"))["sports"]
for sp, n in (("diving", None), ("gym_vault", None), ("trampoline", 55)):
    groups = DIVE if sp == "diving" else {r["rule_id"]: r["rule_id"] for r in A7[sp]["rules"]}
    cfg = dict(name=f"AQA-7 {sp}", parts=[dict(dump=f"{X}/e3/aqa7.json.gz", ev=f"{X}/e3/ev_aqa7.json")], fields=["sport", "score"], target="score",
               groups=groups, filter=["sport", sp])
    if n: cfg.update(split_rule="first_n", n_train=n)
    else: cfg["test_ids"] = sorted(te)
    w(f"aqa7_{sp}", cfg)
SK = {"FS2": "spin", "FS3": "spin", "FS4": "spiral"}
w("unlv", dict(name="UNLV skating", parts=[dict(dump=f"{X}/e3/unlv.json.gz", ev=f"{X}/e3/ev_unlv.json")], fields=["score"], target="score", groups=SK,
               split_rule="first_n", n_train=100))
fisv_test = [l.split()[0] for l in open(f"{X}/data/fisv/test_dataset.txt") if l.strip()]
w("fisv", dict(name="Fis-V", parts=[dict(dump=f"{X}/e3/fisv.json.gz", ev=f"{X}/e3/ev_fisv.json")], fields=["tes", "pcs", "score"], target="tes",
               groups=SK, test_ids=fisv_test))
w("rg", dict(name="RG", parts=[dict(dump=f"{X}/e3/rg.json.gz", ev=f"{X}/e3/ev_rg.json")], fields=["E", "D", "pen", "total", "split"], target="E",
             compose="d_plus_e_minus_pen", total_field="total", groups={"R1": "amplitude", "R2": "legs", "R3": "legs", "R4": "balance", "R5": "balance"}))
print(sorted(os.listdir(C)))
