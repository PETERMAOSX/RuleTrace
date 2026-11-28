"""S5b: MLLM (qwen3.8) for (i) visual-only checks, (ii) grounded feedback on failed checks, (iii) eight-count summary.

Per eight-count call. Image: student crops at each ruled beat (top row) vs the exemplar's same beats (bottom row).
The model receives the STL verdicts and measured values; it must not invent numbers or change STL verdicts.
"""
import os
import argparse, base64, json, time
from pathlib import Path
import cv2, numpy as np, requests
from common import ROOT
from rulefmt import fmt

VID = os.path.join(os.environ.get("AQA_DATA", "data"), "GY_DATABASE/videos_30fps_720p/{}.mp4")
EXEMPLAR = "R05"
CW, CH = 150, 250

PROMPT = """你是健美操教练助手。下面是一名学员在【第 {eight} 个八拍】中有评分标准的各拍。
图片：上排是学员在各拍击拍时刻的画面，下排是标准示范（同一拍）。每格左上角标有拍号。

系统已经用 3D 姿态测量做了判定（"测量判定"），这些结论和数字是可信的，**不要修改、不要编造新的数字或单位**。
单位说明：角度单位是度；距离是"躯干长度的倍数"、脚间距是"髋宽的倍数"，都不是米或厘米。
"与水平面夹角"：正值表示朝上，负值表示朝下（+90 竖直向上，−90 竖直向下，0 水平）。
下面列出的是 PDF 原文标准值；测量判定已按标准示范视频考虑了测量误差，所以实测值与原文数字略有差距时也可能判为达标。不要自己推算新的标准值，也不要提出原文没有的数值要求。
你的任务：
1. 对标为【需看图判断】的要求，根据图片判断学员是否做到：verdict 取 "T"(做到) / "F"(没做到) / "?"(看不清)。
2. 对【测量判定=未达标】的每一条，用一两句话说明学员和标准的差别（可以引用给出的测量值），再给一句具体的改进建议。
3. 用一两句话总结这个八拍学员整体做得怎么样（节奏/幅度/姿态）。
语言：中文，面向学员，具体、友善、不空泛。

各拍信息：
{beats}

只输出 JSON：
{{"visual_checks":[{{"rule_id":"","count":"","verdict":"T|F|?","reason":""}}],
 "feedback":[{{"rule_id":"","count":"","difference":"","advice":""}}],
 "summary":""}}
"""


def crop(cap, t, bb):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000); ok, fr = cap.read()
    if not ok:
        return np.full((CH, CW, 3), 40, np.uint8)
    x0, y0, x1, y1 = bb(t); cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) * 1.3; w = h * CW / CH
    M = np.float32([[CW / w, 0, CW / 2 - cx * CW / w], [0, CH / h, CH / 2 - cy * CH / h]])
    return cv2.warpAffine(fr, M, (CW, CH), borderValue=(30, 30, 30))


def bbox_fn(v):
    d = np.load(ROOT / f"outputs/s2_pose/{v}.npz"); t, b = d["t"], d["bbox"]; ok = ~np.isnan(b).any(1)
    return lambda x: b[ok][np.argmin(np.abs(t[ok] - x))]


def strip(v, counts, beats, cache):
    cap, bb = cache[v]
    cs = {c["count"]: c for c in counts}
    tiles = []
    for cnt in beats:
        im = crop(cap, cs[cnt]["beat_time"], bb)
        cv2.putText(im, cnt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        tiles.append(im)
    return np.hstack(tiles)


def unit_of(p):
    return {"elev": "°", "joint": "°", "between": "°", "dist": "倍躯干长", "shoulder_lift": "倍躯干长", "feet_sep": "倍髋宽"}.get(p.get("signal"), "")


def verdict_str(e):
    return {"T": "达标", "F": "未达标", "?": "无法测量（遮挡/超出画面）", "visual": "需看图判断"}[e["verdict"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+"); ap.add_argument("--eights", nargs="*", type=int)
    ap.add_argument("--model", default="qwen3.8"); ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--tag", default="qwen3.8_v2")
    a = ap.parse_args()
    R = json.loads((ROOT / "rules/rules_v1_cal.json").read_text())["instances"]
    STL = json.loads((ROOT / "outputs/s5a_stl_cal.json").read_text())
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())["videos"]
    cache = {EXEMPLAR: (cv2.VideoCapture(VID.format(EXEMPLAR)), bbox_fn(EXEMPLAR))}
    for v in a.videos:
        cache[v] = (cv2.VideoCapture(VID.format(v)), bbox_fn(v))
        ev = {(e["rule_id"], e["count"]): e for e in STL[v]}
        out_dir = ROOT / "outputs/s5b" / a.tag / v; out_dir.mkdir(parents=True, exist_ok=True)
        for e8 in (a.eights or range(1, 29)):
            inst = [x for x in R if x["eight"] == e8]
            if not inst or (out_dir / f"e{e8:02d}.json").exists():
                continue
            beats = sorted({x["count"] for x in inst}, key=lambda s: int(s.split("-")[1]))
            img = np.vstack([strip(v, A[v]["counts"], beats, cache), strip(EXEMPLAR, A[EXEMPLAR]["counts"], beats, cache)])
            cv2.imwrite(str(out_dir / f"e{e8:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            lines = []
            for cnt in beats:
                lines.append(f"【{cnt} 拍】")
                for x in inst:
                    if x["count"] != cnt: continue
                    e = ev[(x["rule_id"], cnt)]
                    lines.append(f"- rule_id={x['rule_id']} 原文：{x['text'].strip()}")
                    if x["predicates"]:
                        meas = e.get("measured") or []
                        ms = "；".join(f"{fmt(p)}（实测 {m}{unit_of(p)}）" if m is not None else fmt(p) for p, m in zip(x["predicates"], meas + [None] * 9))
                        lines.append(f"  测量判定={verdict_str(e)}；{ms}")
                    if x.get("visual"):
                        lines.append(f"  【需看图判断】{x['visual']}")
            prompt = PROMPT.format(eight=e8, beats="\n".join(lines))
            t0 = time.time()
            r = requests.post(f"{a.url}/api/chat", timeout=1800, json=dict(
                model=a.model, stream=False, think=False, format="json",
                options=dict(temperature=0, seed=0, num_ctx=16384),
                messages=[{"role": "user", "content": prompt,
                           "images": [base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()]}]))
            raw = r.json()["message"]["content"]
            try:
                res = json.loads(raw)
            except Exception:
                res = {"parse_error": raw}
            res.update(eight=e8, prompt=prompt, seconds=round(time.time() - t0, 1), model=a.model)
            (out_dir / f"e{e8:02d}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
            print(f"{v} e{e8:02d}: {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
