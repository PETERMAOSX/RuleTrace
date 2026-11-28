import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from safe_pkl import load
D = sys.argv[1]; out = sys.argv[2]
for name in ("test", "train"):
    s = load(f"{D}/{name}_split.pkl")
    L = [f"{D}/FINADiving_MTL_256s/{a}/{b}" for a, b in s if "ynchron" not in a]
    open(f"{out}/list_{name}.txt", "w").write("\n".join(L) + "\n"); print(name, len(L))
