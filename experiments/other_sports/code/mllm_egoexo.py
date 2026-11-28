"""MLLM baseline on EgoExo-Fitness: 8 frames (same exo view the pose pipeline used) + the official guidance and key points
-> True/False per key point and a 1-5 quality score.
Usage: python mllm_egoexo.py <dump_meta.json> <frames root> <rules_egoexo_qwen38.json> <out.jsonl> [--keys test] [--model qwen3.8:latest]"""
import argparse, base64, glob, hashlib, json, os, re, time
import numpy as np, cv2, requests
ap = argparse.ArgumentParser(); ap.add_argument("meta"); ap.add_argument("root"); ap.add_argument("rules"); ap.add_argument("out")
ap.add_argument("--keys", default="test"); ap.add_argument("--model", default="qwen3.8:latest"); a = ap.parse_args()
META = json.load(open(a.meta))["meta"]; RU = json.load(open(a.rules))
split = lambda rec: "train" if int(hashlib.md5(rec.encode()).hexdigest(), 16) % 2 == 0 else "test"
PROMPT = """You are a certified fitness coach checking one repetition set of the exercise "{act}".
The image shows 8 frames (left to right, top to bottom) sampled evenly over the performance.
Official guidance: {guid}
For EACH key point below, decide whether the performer satisfies it (true) or not (false), then give an overall quality score from 1 (poor) to 5 (excellent).
{kps}
Answer JSON only: {{"kp": [true/false, ... one per key point, in order], "score": <1-5>}}"""
fidx = {}
def frames(rec, view):
    if (rec, view) not in fidx:
        fs = glob.glob(f"{a.root}/**/{rec}/{view}/*.jpg", recursive=True) or glob.glob(f"{a.root}/**/{rec}/*{view}*/*.jpg", recursive=True)
        fidx.clear(); fidx[(rec, view)] = {int(re.findall(r"\d+", os.path.basename(f))[-1]): f for f in fs}
    return fidx[(rec, view)]
done = {json.loads(l)["key"] for l in open(a.out)} if os.path.exists(a.out) else set()
fo = open(a.out, "a"); t0 = time.time(); n = 0
for key, v in sorted(META.items(), key=lambda kv: (kv[1]["rec"], kv[0])):
    if key in done or v["action"] not in RU or (a.keys != "all" and split(v.get("actor", v["rec"])) != a.keys): continue
    F = frames(v["rec"], v["view"]); st, ed = v["st_ed"]; avail = np.array(sorted(f for f in F if st <= f <= ed))
    if len(avail) < 8: continue
    ims = []
    for t in np.linspace(0, len(avail) - 1, 8).astype(int):
        im = cv2.imread(F[avail[t]]); ims.append(cv2.resize(im, (320, 180)) if im is not None else np.zeros((180, 320, 3), np.uint8))
    g = np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])])
    b64 = base64.b64encode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    R = RU[v["action"]]; kps = "\n".join(f"{i+1}. {k}" for i, k in enumerate(R["keypoints"]))
    out = None
    for _ in range(3):
        try:
            r = requests.post("http://127.0.0.1:11434/api/chat", json=dict(model=a.model, stream=False, think=False, format="json", options=dict(temperature=0, seed=0),
                messages=[{"role": "user", "content": PROMPT.format(act=v["action"], guid=R["guidance"], kps=kps), "images": [b64]}]), timeout=600).json()
            out = json.loads(r["message"]["content"]); break
        except Exception:
            time.sleep(2)
    fo.write(json.dumps(dict(key=key, action=v["action"], kp=(out or {}).get("kp"), score=(out or {}).get("score"))) + "\n"); fo.flush(); n += 1
    if n % 25 == 0: print(n, key, out, f"{(time.time()-t0)/n:.1f}s/instance", flush=True)
print("done", n)
