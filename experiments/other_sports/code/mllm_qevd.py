"""MLLM baseline on QEVD: 8 frames of each exercise bout + the same written requirements -> a 0-10 rating per requirement.
Usage: python mllm_qevd.py <qevd dir> <ev_qevd.json> <out.jsonl> [--model qwen3.8:latest]"""
import argparse, base64, json, os, time
import numpy as np, cv2, requests
ap = argparse.ArgumentParser(); ap.add_argument("q"); ap.add_argument("ev"); ap.add_argument("out"); ap.add_argument("--model", default="qwen3.8:latest")
a = ap.parse_args()
RU = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_qevd_v1.json")))["exercises"]
EV = json.load(open(a.ev))
PROMPT = """You are a certified fitness coach. The image shows 8 frames (left to right, top to bottom) sampled evenly from one set of "{ex}".
Rate how well the person meets EACH requirement over the whole set, from 0 (not at all) to 10 (perfectly):
{reqs}
Answer JSON only: {{"scores": {{"<rule id>": <0-10>, ...}}, "reason": "<one sentence>"}}"""
done = {json.loads(l)["key"] for l in open(a.out)} if os.path.exists(a.out) else set()
fo = open(a.out, "a"); t0 = time.time(); n = 0
caps = {}
for key, v in EV.items():
    if key in done or v["exercise"] not in RU or not v["rules"]: continue
    vid = v["video"]; cap = caps.get(vid) or cv2.VideoCapture(f"{a.q}/data/{vid}.mp4"); caps = {vid: cap}
    ims = []
    for t in np.linspace(v["start"], v["end"] - 1, 8).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t)); ok, fr = cap.read()
        ims.append(cv2.resize(fr, (320, 180)) if ok else np.zeros((180, 320, 3), np.uint8))
    g = np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])])
    b64 = base64.b64encode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    reqs = "\n".join(f"- {r['rule_id']}: {r['text']}" for r in RU[v["exercise"]]["rules"])
    out = None
    for _ in range(3):
        try:
            r = requests.post("http://127.0.0.1:11434/api/chat", json=dict(model=a.model, stream=False, think=False, format="json", options=dict(temperature=0),
                messages=[{"role": "user", "content": PROMPT.format(ex=v["exercise"], reqs=reqs), "images": [b64]}]), timeout=600).json()
            out = json.loads(r["message"]["content"]); break
        except Exception:
            time.sleep(2)
    fo.write(json.dumps(dict(key=key, exercise=v["exercise"], scores=(out or {}).get("scores"), reason=(out or {}).get("reason"))) + "\n"); fo.flush()
    n += 1
    if n % 25 == 0: print(n, key, out, f"{(time.time()-t0)/n:.1f}s/bout", flush=True)
print("done", n)
