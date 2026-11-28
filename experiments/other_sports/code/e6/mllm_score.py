"""E6: MLLM direct-scoring baseline on AQA-7, MTL-AQA, UNLV and Fis-V test splits: 8 evenly spaced frames + the same rule
document as RuleTrace -> a score on the label's own scale. Usage: python mllm_score.py <dataset> <out.jsonl> [--model qwen3.8:latest] [--url ...]"""
import argparse, base64, json, os, re, subprocess
import numpy as np, cv2, requests
from scipy.io import loadmat
ap = argparse.ArgumentParser(); ap.add_argument("ds"); ap.add_argument("out"); ap.add_argument("--model", default="qwen3.8:latest"); ap.add_argument("--url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
a = ap.parse_args(); X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds")
doc = lambda p: re.sub(r"\n{3,}", "\n\n", subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True, text=True).stdout)[:6000]
items = []                                                      # (key, video, frame range or None)
if a.ds == "mtlaqa":
    A = json.load(open(f"{X}/code/mtlaqa_ann.json")); rules = doc(f"{X}/rules/diving_rules.pdf")
    items = [(k, f"{X}/data/mtlaqa/clips/{k[:2]}/{k[4:]}.mp4") for k, v in sorted(A.items()) if v["test"]]
    ask = "Judge only the EXECUTION of this dive (not its difficulty) and give the award a judge would give on the official 0-10 scale in half points."
elif a.ds.startswith("aqa7"):
    sp = a.ds.split("_", 1)[1]; L = [v for k, v in loadmat(f"{X}/data/aqa7/AQA-7/Split_4/split_4_test_list.mat").items() if not k.startswith("__")][0]
    cls = {"diving": 1, "gym_vault": 2}[sp]; items = [(f"{sp}__{int(i):03d}", f"{X}/data/aqa7/AQA-7/Actions/{sp}/{int(i):03d}.avi") for c, i, s in L if int(c) == cls]
    rules = doc(f"{X}/rules/diving_rules.pdf" if sp == "diving" else f"{X}/rules/aqa7_rules.pdf")
    ask = ("Give the total score of this dive as on the scoreboard (difficulty x execution, typically 20-110)." if sp == "diving"
           else "Give the final vault score as on the scoreboard (difficulty + execution, typically 12-17).")
elif a.ds in ("unlv", "fisv"):
    rules = doc(f"{X}/code/skating_rules.pdf")
    if a.ds == "unlv": items = [(f"{i:03d}", f"{X}/data/unlv/figure_skating/figure_skating_samples/{i:03d}.avi") for i in range(101, 172)]
    else: items = [(l.split()[0], f"{X}/data/fisv/videos/{l.split()[0]}.mp4") for l in open(f"{X}/data/fisv/test_dataset.txt") if l.strip()]
    ask = ("Give the total score of this ladies' short program (technical + program components - deductions, typically 20-80)." if a.ds == "unlv"
           else "Give the technical element score (TES) of this ladies' short program (typically 15-45).")
PROMPT = """You are an international judge. The image shows 8 frames sampled evenly from one complete performance (left to right, top to bottom).
The execution requirements of the sport are:
{rules}
{ask}
Answer with JSON only: {{"score": <number>, "reason": "<one sentence>"}}"""
done = {json.loads(l)["key"] for l in open(a.out)} if os.path.exists(a.out) else set(); fo = open(a.out, "a")
for key, vid in items:
    if key in done: continue
    cap = cv2.VideoCapture(vid); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); ims = []
    for t in np.linspace(0.03 * N, 0.97 * N, 8).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t)); ok, fr = cap.read(); ims.append(cv2.resize(fr, (384, 216)) if ok else np.zeros((216, 384, 3), np.uint8))
    g = np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])]); b64 = base64.b64encode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    out = None
    for _ in range(3):
        try:
            r = requests.post(f"{a.url}/api/chat", json=dict(model=a.model, stream=False, think=False, format="json", options=dict(temperature=0, seed=0, num_ctx=16384),
                              messages=[{"role": "user", "content": PROMPT.format(rules=rules, ask=ask), "images": [b64]}]), timeout=600).json()
            out = json.loads(r["message"]["content"]); break
        except Exception: pass
    fo.write(json.dumps(dict(key=key, score=(out or {}).get("score"), reason=(out or {}).get("reason"))) + "\n"); fo.flush()
print("done", a.ds)
