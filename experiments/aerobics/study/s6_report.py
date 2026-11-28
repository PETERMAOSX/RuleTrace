"""S6b: per-student HTML report + class overview for teachers. Everything rendered from the structured records."""
import argparse, html, json, shutil
from pathlib import Path
import cv2, numpy as np
from common import ROOT, DUPS
from rulefmt import fmt
from s6_score import score_video, sig, visual_verdicts, EXCLUDE
import s5b_mllm as M

OUT = ROOT / "outputs/reports"
CSS = """
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mut:#6e6e73;--line:#e4e2dd;--ok:#2f9e6b;--bad:#d1453b;--unk:#b7791f;--acc:#3b5bdb}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--card:#1e1e1e;--ink:#eee;--mut:#9a9a9f;--line:#333;--ok:#4cc38a;--bad:#ff6b5e;--unk:#e0a54b;--acc:#7c93ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:0 auto;padding:20px 16px 60px}h1{font-size:24px;margin:4px 0}h2{font-size:18px;margin:28px 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.kpi b{display:block;font-size:28px}.kpi span{color:var(--mut);font-size:13px}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:6px}.bar i{display:block;height:100%;background:var(--acc)}
.tl{display:grid;grid-template-columns:repeat(14,1fr);gap:4px}.tl a{display:block;text-align:center;padding:6px 0;border-radius:6px;color:#fff;text-decoration:none;font-size:12px}
img.strip{width:100%;max-width:780px;border-radius:8px;display:block}table{width:100%;border-collapse:collapse;font-size:14px}td,th{border-top:1px solid var(--line);padding:7px 6px;vertical-align:top;text-align:left}
th{color:var(--mut);font-weight:500}.T{color:var(--ok)}.F{color:var(--bad)}.U{color:var(--unk)}.mut{color:var(--mut);font-size:13px}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line);margin-right:6px}
.fb{margin:2px 0}.fb b{font-weight:600}@media(max-width:640px){.tl{grid-template-columns:repeat(7,1fr)}td:nth-child(4){display:none}}
"""
ICON = {"T": ("✔ 达标", "T"), "F": ("✘ 未达标", "F"), "?": ("? 无法判断", "U"), "visual": ("👁 看图判断", "U")}


def color(u):
    if u is None:
        return "#9a9a9f"
    u = float(np.clip(u, 0, 1))
    return f"hsl({int(120 * u)},55%,45%)"


def load_mllm(v, model="qwen3.8_v3"):
    d = {}
    for f in (ROOT / "outputs/s5b" / model / v).glob("e*.json"):
        j = json.loads(f.read_text()); d[j["eight"]] = j
    return d


def build(v, R, STL, A, scores, img_cache):
    out = OUT / v; out.mkdir(parents=True, exist_ok=True)
    ev = {(e["rule_id"], e["count"]): e for e in STL[v]}
    ml = load_mllm(v); vis = visual_verdicts(v)
    counts = {c["count"]: c for c in A["videos"][v]["counts"]}
    T = A["beat_period"]
    sc = scores
    per8, probs, unk = {}, [], []
    sections = []
    for e8 in range(1, 29):
        inst = [x for x in R if x["eight"] == e8]
        beats = sorted({x["count"] for x in inst}, key=lambda s: int(s.split("-")[1])) or [f"{e8}-{b}" for b in range(1, 9)]
        src = ROOT / f"outputs/s5b/qwen3.8_v3/{v}/e{e8:02d}.jpg"
        if src.exists():
            shutil.copy(src, out / f"e{e8:02d}.jpg")
        else:
            img = np.vstack([M.strip(v, A["videos"][v]["counts"], beats, img_cache),
                             M.strip(M.EXEMPLAR, A["videos"][M.EXEMPLAR]["counts"], beats, img_cache)])
            cv2.imwrite(str(out / f"e{e8:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        fbk = {(f.get("rule_id"), f.get("count")): f for f in ml.get(e8, {}).get("feedback", [])}
        vrs = {(f.get("rule_id"), f.get("count")): f for f in ml.get(e8, {}).get("visual_checks", [])}
        rows, us = [], []
        for x in sorted(inst, key=lambda z: int(z["count"].split("-")[1])):
            e = ev[(x["rule_id"], x["count"])]
            verdict = e["verdict"]
            if verdict == "visual":
                vv = vrs.get((x["rule_id"], x["count"]), {})
                verdict = vv.get("verdict", "visual") if vv.get("verdict") in ("T", "F", "?") else "visual"
            u = sig(e["rho"] / 0.5) if e.get("rho") is not None else (1.0 if verdict == "T" else 0.0 if verdict == "F" else None)
            if u is not None:
                us.append(u)
            lab, cls = ICON[verdict]
            meas = e.get("measured") or []
            mtxt = "<br>".join(html.escape(fmt(p)) + (f"　<span class=mut>实测 {m}</span>" if m is not None else "")
                               for p, m in zip(x["predicates"], meas + [None] * 9)) or "—"
            f = fbk.get((x["rule_id"], x["count"])); vr = vrs.get((x["rule_id"], x["count"]))
            note = ""
            if f:
                note = f"<div class=fb><b>差别：</b>{html.escape(f.get('difference',''))}</div><div class=fb><b>建议：</b>{html.escape(f.get('advice',''))}</div>"
            elif vr:
                note = f"<div class=fb>{html.escape(vr.get('reason',''))}</div>"
            if verdict == "F":
                probs.append((u if u is not None else 0, x["count"], x["text"].strip(), f))
            if verdict in ("?",):
                unk.append((x["count"], x["text"].strip(), e.get("why", "关键点不可见")))
            rows.append(f"<tr><td><b>{x['count']}</b></td><td>{html.escape(x['text'].strip())}<br><span class=mut>PDF 第 {x['source']['pages']} 页"
                        f"{'（反面镜像）' if x['side']=='back' else ''}</span></td><td class={cls}>{lab}</td><td>{mtxt}</td><td>{note}</td></tr>")
        lags = [counts[f"{e8}-{b}"]["delta"] for b in range(1, 9)]
        sims = [1 - counts[f"{e8}-{b}"]["cost"] for b in range(1, 9) if counts[f"{e8}-{b}"]["cost"] is not None]
        u8 = np.mean(us) if us else (np.mean(sims) if sims else None)
        per8[e8] = u8
        summ = ml.get(e8, {}).get("summary", "")
        lag = np.mean(lags)
        rhythm_txt = "节奏准确" if abs(lag) <= T / 4 else (f"整体{'慢' if lag > 0 else '快'}了约 {abs(lag):.2f} 秒")
        table = ("<table><tr><th>拍</th><th>标准（原文）</th><th>判定</th><th>测量</th><th>说明与建议</th></tr>" + "".join(rows) + "</table>") if rows \
            else "<p class=mut>PDF 对这个八拍没有写具体标准，按与标准示范的动作相似度评价。</p>"
        sections.append(f"""<section class=card id=e{e8}><h2>第 {e8} 个八拍 <span class=tag>{rhythm_txt}</span>
<span class=tag>动作相似度 {np.mean(sims)*100:.0f}%</span></h2><img class=strip src="e{e8:02d}.jpg" alt="第{e8}个八拍：上为学员，下为标准示范">
<p class=mut>上排：学员各拍击拍时刻；下排：标准示范同一拍。</p>{('<p>' + html.escape(summ) + '</p>') if summ else ''}{table}</section>""")
    tl = "".join(f'<a href="#e{e}" style="background:{color(per8[e])}" title="第{e}个八拍">{e}</a>' for e in range(1, 29))
    probs.sort(key=lambda z: z[0])
    top = "".join(f"<li><b>{c}</b> {html.escape(t)}" + (f"<br><span class=mut>{html.escape(f.get('advice',''))}</span>" if f else "") + "</li>" for _, c, t, f in probs[:5])
    unk_html = "".join(f"<li>{c} {html.escape(t)} <span class=mut>（{html.escape(str(w))}）</span></li>" for c, t, w in unk) or "<li>无</li>"
    kp = lambda name, val, note: f"<div class=kpi><span>{name}</span><b>{val:.0f}</b><div class=bar><i style='width:{val:.0f}%'></i></div><span>{note}</span></div>"
    page = f"""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{v} 动作质量报告</title><style>{CSS}</style><main>
<p class=mut><a href="../index.html">← 全班总览</a></p><h1>{v} · 健美操动作质量报告</h1>
<p class=mut>完整动作 28 个八拍 / 224 拍 · 套路区间 {A['videos'][v]['counts'][0]['start']:.1f}–{A['videos'][v]['counts'][-1]['end']:.1f} 秒 · 规则 v1（{len(R)} 项逐拍检查）</p>
<div class="card kpis">{kp('综合', sc['total'], '规则 50% · 节奏 25% · 相似度 25%')}{kp('规则达标度', sc['rule'], f"可判覆盖率 {sc['coverage']*100:.0f}%")}
{kp('节奏', sc['rhythm'], '踩准拍（误差 ≤ 1/4 拍）的比例')}{kp('动作相似度', sc['form'], '与标准示范的姿态相似度')}</div>
<div class=card><b>各八拍表现</b>（点击跳转；绿=好，红=需改进）<div class=tl style="margin-top:8px">{tl}</div></div>
<div class=card><b>最需要改进的 5 处</b><ol>{top or '<li>无明显问题</li>'}</ol></div>
{''.join(sections)}
<div class=card><b>无法判断的项目</b>（遮挡、出画或视频截断，不计入扣分）<ul>{unk_html}</ul></div>
<p class=mut>说明：分数由 3D 姿态测量按规则计算；文字说明由视觉大模型 qwen3.8 根据测量结果生成。规则来源《完整动作标准.pdf》。本报告为训练参考，不是官方裁判评分。</p>
</main></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    return per8, probs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("videos", nargs="*")
    a = ap.parse_args()
    R = json.loads((ROOT / "rules/rules_v1_cal.json").read_text())["instances"]
    STL = json.loads((ROOT / "outputs/s5a_stl_cal.json").read_text())
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())
    vids = a.videos or sorted(v for v in STL if v not in EXCLUDE)
    import cv2 as _cv
    cache = {M.EXEMPLAR: (_cv.VideoCapture(M.VID.format(M.EXEMPLAR)), M.bbox_fn(M.EXEMPLAR))}
    allscores, fails = {}, {}
    for v in vids:
        cache[v] = (_cv.VideoCapture(M.VID.format(v)), M.bbox_fn(v))
        s = score_video(v, STL, A); allscores[v] = s
        _, probs = build(v, R, STL, A, s, cache)
        for _, c, t, _f in probs:
            fails.setdefault((c, t), []).append(v)
        print(v, "report done", flush=True)
    # class overview (teacher view)
    rows = "".join(f"<tr><td><a href='{v}/index.html'>{v.rsplit('_',1)[0]}</a></td><td><b>{s['total']:.0f}</b></td><td>{s['rule']:.0f}</td>"
                   f"<td>{s['rhythm']:.0f}</td><td>{s['form']:.0f}</td><td>{s['coverage']*100:.0f}%</td></tr>"
                   for v, s in sorted(allscores.items(), key=lambda kv: -kv[1]["total"]))
    common = sorted(fails.items(), key=lambda kv: -len(kv[1]))[:12]
    def warn(vs):
        return " <span style='color:var(--unk)'>⚠ 几乎全员未达标（含满分学员），更可能是规则理解或测量问题，请老师核对该条标准</span>" if len(vs) >= 0.9 * len(vids) else ""
    crow = "".join(f"<tr><td><b>{c}</b></td><td>{html.escape(t)}{warn(vs)}</td><td>{len(vs)}/{len(vids)}</td></tr>" for (c, t), vs in common)
    page = f"""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>健美操全班总览</title><style>{CSS}</style><main><h1>全班动作质量总览</h1>
<p class=mut>{len(vids)} 名学员 · 点击姓名查看个人报告</p>
<div class=card><table><tr><th>学员</th><th>综合</th><th>规则达标度</th><th>节奏</th><th>动作相似度</th><th>可判覆盖率</th></tr>{rows}</table></div>
<div class=card><b>全班最常见的问题</b>（未达标人数最多的标准）<table><tr><th>拍</th><th>标准</th><th>未达标人数</th></tr>{crow}</table></div>
</main></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
