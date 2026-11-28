"""MLLM judge baseline on RG (test split): 8 frames of the routine + the same rule document -> execution score (0-10) and
a verdict per requirement. Usage: python mllm_rg.py <rg dir> <rules.json> <out.jsonl> [--model qwen3.8:latest]"""
import argparse, base64, json, os, time
import numpy as np, cv2, requests
ap = argparse.ArgumentParser(); ap.add_argument("rg"); ap.add_argument("rules"); ap.add_argument("out"); ap.add_argument("--model", default="qwen3.8:latest"); a = ap.parse_args()
RU = json.load(open(a.rules))["rules"]
reqs = "\n".join(f"- {r['rule_id']}: {r['text']}" for r in RU)
PROMPT = """You are an FIG rhythmic gymnastics execution judge. The image shows 8 frames (left to right, top to bottom) sampled evenly from one individual routine ({app}).
Judge only the body technique. For each requirement say whether the gymnast meets it, then give the execution score (E, 0-10; typical elite range 5-9).
Requirements:
{reqs}
Answer JSON only: {{"verdicts": {{"R1": true/false, ...}}, "E": <number>}}"""
test = [l.split()[0] for l in open(f"{a.rg}/test.txt") if l.split() and l.split()[0][0].isalpha() and l.split()[0] != "Video_Name"]
done = {json.loads(l)["key"] for l in open(a.out)} if os.path.exists(a.out) else set()
fo = open(a.out, "a"); t0 = time.time(); n = 0
for k in test:
    if k in done: continue
    cap = cv2.VideoCapture(f"{a.rg}/videos/{k}.mp4"); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); ims = []
    for t in np.linspace(0.05 * N, 0.95 * N, 8).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t)); ok, fr = cap.read(); ims.append(cv2.resize(fr, (320, 180)) if ok else np.zeros((180, 320, 3), np.uint8))
    g = np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])]); b64 = base64.b64encode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    out = None
    for _ in range(3):
        try:
            r = requests.post("http://127.0.0.1:11434/api/chat", json=dict(model=a.model, stream=False, think=False, format="json", options=dict(temperature=0, seed=0),
                messages=[{"role": "user", "content": PROMPT.format(app=k.split("_")[0], reqs=reqs), "images": [b64]}]), timeout=600).json()
            out = json.loads(r["message"]["content"]); break
        except Exception:
            time.sleep(2)
    fo.write(json.dumps(dict(key=k, E=(out or {}).get("E"), verdicts=(out or {}).get("verdicts"))) + "\n"); fo.flush(); n += 1
    if n % 25 == 0: print(n, k, out, f"{(time.time() - t0) / n:.1f}s", flush=True)
print("done", n)
