"""S3 viz: per eight-count strips of performer-centred crops, student vs reference, + HTML."""
import os
import argparse, json, html
from pathlib import Path
import cv2, numpy as np
from common import ROOT

VID = os.path.join(os.environ.get("AQA_DATA", "data"), "GY_DATABASE/videos_30fps_720p/{}.mp4")
CW, CH = 120, 200
COL = {"ok": (80, 200, 80), "mismatch": (40, 40, 230), "low_visibility": (0, 180, 255), "out_of_video": (120, 120, 120)}


def grab(cap, t, bbox_fn):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000); ok, fr = cap.read()
    if not ok:
        return np.full((CH, CW, 3), 40, np.uint8)
    x0, y0, x1, y1 = bbox_fn(t)
    cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) * 1.35
    w = h * CW / CH
    M = np.float32([[CW / w, 0, CW / 2 - cx * CW / w], [0, CH / h, CH / 2 - cy * CH / h]])
    return cv2.warpAffine(fr, M, (CW, CH), borderValue=(30, 30, 30))


def bbox_fn_for(v):
    d = np.load(ROOT / f"outputs/s2_pose/{v}.npz"); t, b = d["t"], d["bbox"]
    ok = ~np.isnan(b).any(1)
    # pose ran on the normalized 720p video already
    def f(x):
        i = np.argmin(np.abs(t[ok] - x)); return b[ok][i]
    return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("videos", nargs="+"); ap.add_argument("--ref", default="R03")
    a = ap.parse_args()
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())
    ref = A["videos"][a.ref]["counts"]; rcap = cv2.VideoCapture(VID.format(a.ref)); rbb = bbox_fn_for(a.ref)
    for v in a.videos:
        out = ROOT / "outputs/s3_viz" / v; out.mkdir(parents=True, exist_ok=True)
        cnt = A["videos"][v]["counts"]; cap = cv2.VideoCapture(VID.format(v)); bb = bbox_fn_for(v)
        rows = []
        for e in range(1, 29):
            cs = [c for c in cnt if c["eight"] == e]; rs = [c for c in ref if c["eight"] == e]
            top, bot = [], []
            for c, r in zip(cs, rs):
                im = grab(cap, c["start"], bb); cv2.rectangle(im, (0, 0), (CW - 1, CH - 1), COL[c["status"]], 4)
                cv2.putText(im, c["count"], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(im, f"{c['delta']:+.2f}s", (6, CH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                top.append(im); bot.append(grab(rcap, r["start"], rbb))
            cv2.imwrite(str(out / f"e{e:02d}.jpg"), np.vstack([np.hstack(top), np.hstack(bot)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
            n_bad = sum(c["status"] != "ok" for c in cs)
            rows.append(f"<h3>第 {e} 个八拍 <small>{cs[0]['start']:.2f}–{cs[-1]['end']:.2f}s · 偏差均值 "
                        f"{np.mean([c['delta'] for c in cs]):+.2f}s · 异常 {n_bad}</small></h3><img src='e{e:02d}.jpg'>")
        page = f"""<!doctype html><meta charset=utf-8><title>{v} 分割检查</title>
<style>body{{font-family:-apple-system,sans-serif;background:#1b1b1b;color:#ddd;margin:16px}}img{{max-width:100%;border-radius:4px}}
small{{color:#999;font-weight:normal}}.k span{{display:inline-block;margin-right:14px}}</style>
<h1>{html.escape(v)} · 子动作分割检查</h1>
<p>每个八拍两行：<b>上行=该学员</b>（每拍起点帧，左下角为相对音乐节拍的个人偏差），<b>下行=参考视频 {a.ref}</b> 同一拍。</p>
<p class=k><span style=color:#50c850>■ 正常</span><span style=color:#e62828>■ 动作不符（代价离群）</span><span style=color:#ffb400>■ 关键点不可见</span><span style=color:#888>■ 超出视频</span></p>
{''.join(rows)}"""
        (out / "index.html").write_text(page, encoding="utf-8")
        print(v, "done")


if __name__ == "__main__":
    main()
