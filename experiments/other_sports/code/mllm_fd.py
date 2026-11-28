"""MLLM direct-scoring baseline on FineDiving: 8 frames (2 take-off, 4 flight, 2 entry) + the rule document -> judge award 0-10.
Usage: python mllm_fd.py list_test.txt out.jsonl --model qwen3.8 [--norules]"""
import argparse, base64, json, os, sys, time, glob
import numpy as np, cv2, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from safe_pkl import load
ap = argparse.ArgumentParser(); ap.add_argument("lst"); ap.add_argument("out"); ap.add_argument("--model", default="qwen3.8")
ap.add_argument("--norules", action="store_true"); ap.add_argument("--url", default="http://127.0.0.1:11434/api/chat")
a = ap.parse_args()
D = os.environ.get("FD_ROOT"); FINE = load(D + "FineDiving_fine-grained_annotation.pkl"); COARSE = load(D + "FineDiving_coarse_annotation.pkl")
RU = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_diving_v1.json")))["rules"]
RULES = "\n".join(f"- {r['rule_id']} ({r['phase']}, {r['clause']}): {r['text']}" for r in RU)
POS = {"a": "straight", "b": "pike", "c": "tuck", "d": "free"}
PROMPT = """You are an international diving judge (World Aquatics rules). The image shows 8 frames of ONE dive in time order (left to right, top to bottom): 2 take-off, 4 flight, 2 entry frames.
Dive code {code} ({pos} position). Judge only the EXECUTION, not the difficulty.
{rules}
Award on the official 0-10 scale in half points: 10 excellent; 8.5-9.5 very good; 7.0-8.0 good; 5.0-6.5 satisfactory; 2.5-4.5 deficient; 0.5-2.0 unsatisfactory; 0 failed.
Answer with JSON only: {{"award": <number>, "reason": "<one sentence>"}}"""
RTXT = "Check these execution requirements:\n" + RULES


def grid(clip, key):
    fs = sorted(glob.glob(clip + "/*.jpg")); lab = FINE[key]["frames_labels"][:len(fs)]
    idx = np.arange(len(lab)); take = idx[lab <= 7]; ent = idx[lab == 36]; fl = idx[(lab > 7) & (lab != 36) & (lab != 38)]
    pick = lambda arr, k: list(arr[np.linspace(0, len(arr) - 1, k).astype(int)]) if len(arr) else []
    sel = pick(take, 2) + pick(fl, 4) + pick(ent[: max(1, len(ent) // 2)], 2)
    while len(sel) < 8: sel.append(sel[-1] if sel else 0)
    ims = [cv2.resize(cv2.imread(fs[i]), (384, 216)) for i in sel[:8]]
    g = np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])])
    return base64.b64encode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()


done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["key"] for l in open(a.out)}
fo = open(a.out, "a"); t0 = time.time()
for n, clip in enumerate(l.strip() for l in open(a.lst) if l.strip()):
    k1, k2 = clip.rstrip("/").split("/")[-2:]; key = (k1, int(k2)); name = f"{k1}__{k2}"
    if name in done: continue
    code = COARSE[key]["action_type"]
    text = PROMPT.format(code=code, pos=POS[code[-1]], rules="" if a.norules else RTXT)
    body = dict(model=a.model, stream=False, format="json", think=False, options=dict(temperature=0),
                messages=[{"role": "user", "content": text, "images": [grid(clip, key)]}])
    out = None
    for t in range(4):
        try:
            r = requests.post(a.url, json=body, timeout=600).json(); out = json.loads(r["message"]["content"]); break
        except Exception as e:
            time.sleep(3)
    fo.write(json.dumps(dict(key=name, award=None if out is None else out.get("award"), reason=None if out is None else out.get("reason"),
                             judge_mean=float(np.mean(COARSE[key]["judge_scores"])))) + "\n"); fo.flush()
    if n % 20 == 0: print(n, name, out, f"{(time.time()-t0)/(n+1):.1f}s/clip", flush=True)
