"""Baseline B0: MLLM-as-judge. Same visual evidence (student vs exemplar, all 8 beats) + PDF text for the
eight-count, NO pose measurements, NO compiled predicates. Score 0-100 per eight-count; video = mean."""
import argparse, base64, json, os, re, time
import cv2, numpy as np, requests
from common import ROOT
import s5b_mllm as M

PROMPT = """你是健美操裁判。图片上排是学员在第 {eight} 个八拍 8 拍击拍时刻的画面，下排是标准示范的同一拍。
该八拍的动作标准原文如下（没有写到的拍视为过渡动作，要求与示范一致、节奏连贯）：
{rules}
请对学员这个八拍的动作质量打分（0-100，100 为与标准完全一致），并用一句话说明理由。
只输出 JSON：{{"score": 整数, "reason": ""}}"""


def call(a, text, b64, tries=6):
    for k in range(tries):
        try:
            if a.api == "ollama":
                body = dict(model=a.model, stream=False, think=a.think, options=dict(temperature=0, seed=0, num_ctx=8192),
                            messages=[{"role": "user", "content": text, "images": [b64]}])
                if not a.think and not a.nofmt:
                    body["format"] = "json"
                js = requests.post(f"{a.url}/api/chat", timeout=3600, json=body).json()
                return js["message"]["content"]
            body = dict(model=a.model, temperature=0, seed=0, max_tokens=8192 if a.think else 512,
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                            {"type": "text", "text": text}]}])
            js = requests.post(f"{a.url}/v1/chat/completions", timeout=3600, json=body).json()
            return js["choices"][0]["message"]["content"] or ""
        except Exception as ex:
            print("retry", k, repr(ex)[:200], flush=True); time.sleep(30)
    raise RuntimeError("model call failed")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("videos", nargs="+")
    ap.add_argument("--model", default="qwen3.8"); ap.add_argument("--url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--api", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--nofmt", action="store_true", help="do not force JSON mode (parse JSON from free text)")
    ap.add_argument("--think", action="store_true", help="let a thinking model think (output parsed after </think>)")
    a = ap.parse_args()
    R = json.loads((ROOT / "rules/rules_v1.json").read_text())["instances"]
    A = json.loads((ROOT / "outputs/s3_alignment_nodtw.json").read_text())["videos"]  # music grid only
    cache = {M.EXEMPLAR: (cv2.VideoCapture(M.VID.format(M.EXEMPLAR)), M.bbox_fn(M.EXEMPLAR))}
    for v in a.videos:
        cache[v] = (cv2.VideoCapture(M.VID.format(v)), M.bbox_fn(v))
        out = ROOT / ("outputs/base_mllm_direct" + a.tag) / v; out.mkdir(parents=True, exist_ok=True)
        for e8 in range(1, 29):
            f = out / f"e{e8:02d}.json"
            if f.exists():
                continue
            beats = [f"{e8}-{b}" for b in range(1, 9)]
            img = np.vstack([M.strip(v, A[v]["counts"], beats, cache), M.strip(M.EXEMPLAR, A[M.EXEMPLAR]["counts"], beats, cache)])
            img = cv2.resize(img, (img.shape[1] * 2 // 3, img.shape[0] * 2 // 3))
            texts = sorted({(x["beat"], x["text"].strip()) for x in R if x["eight"] == e8})
            rules = "\n".join(f"- 第 {b} 拍：{t}" for b, t in texts) or "（无具体标准）"
            t0 = time.time()
            b64 = base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()
            text = PROMPT.format(eight=e8, rules=rules)
            raw = call(a, text, b64)
            ans = raw.split("</think>")[-1]
            try:
                d = json.loads(re.search(r"\{.*\}", ans, re.S).group(0))
            except Exception:
                m = re.search(r'"?score"?\s*[:：]\s*(\d+)', ans); d = {"score": int(m.group(1)) if m else None, "raw": raw[-2000:]}
            d.update(eight=e8, seconds=round(time.time() - t0, 1))
            f.write_text(json.dumps(d, ensure_ascii=False))
        print(v, "done", flush=True)


if __name__ == "__main__":
    main()
