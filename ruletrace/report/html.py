"""Self-contained HTML report (Chinese UI) rendered from result.json. Every verdict links to the document sentence,
the measured value and a clip of the count it refers to."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from ..predicates import fmt

CSS = """:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mut:#6e6e73;--line:#e4e2dd;--ok:#2f9e6b;--bad:#d1453b;--unk:#b7791f;--acc:#3b5bdb}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--card:#1e1e1e;--ink:#eee;--mut:#9a9a9f;--line:#333;--ok:#4cc38a;--bad:#ff6b5e;--unk:#e0a54b;--acc:#7c93ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main{max-width:1120px;margin:0 auto;padding:20px 16px 60px}h1{font-size:24px;margin:4px 0}h2{font-size:18px;margin:4px 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.kpi b{display:block;font-size:30px}.kpi span{color:var(--mut);font-size:13px}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:6px}.bar i{display:block;height:100%;background:var(--acc)}
.tl{display:grid;grid-template-columns:repeat(14,1fr);gap:4px}.tl a{display:block;text-align:center;padding:6px 0;border-radius:6px;color:#fff;text-decoration:none;font-size:12px}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{border-top:1px solid var(--line);padding:7px 6px;vertical-align:top;text-align:left}
th{color:var(--mut);font-weight:500}.T{color:var(--ok)}.F{color:var(--bad)}.U{color:var(--unk)}.mut{color:var(--mut);font-size:13px}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line);margin-right:6px;font-weight:400}
.fb{margin:2px 0}.fb b{font-weight:600}.e8{display:grid;grid-template-columns:minmax(260px,380px) 1fr;gap:16px;align-items:start}
.e8 img.big{width:100%;border-radius:8px;display:block}img.cg{width:150px;border-radius:6px;display:block}
.phases{display:flex;gap:2px;height:30px;border-radius:6px;overflow:hidden;margin:8px 0 4px}.phases div{display:flex;align-items:center;justify-content:center;color:#fff;font-size:12px;white-space:nowrap;overflow:hidden}
.thumbs{display:grid;grid-template-columns:repeat(6,1fr);gap:6px}.thumbs figure{margin:0}.thumbs img{width:100%;border-radius:6px}.thumbs figcaption{font-size:12px;color:var(--mut);text-align:center}
@media(max-width:760px){.e8{grid-template-columns:1fr}.tl{grid-template-columns:repeat(7,1fr)}.thumbs{grid-template-columns:repeat(3,1fr)}td:nth-child(5){display:none}}"""
ICON = {"T": ("✔ 达标", "T"), "F": ("✘ 未达标", "F"), "?": ("? 无法判断", "U"), "visual": ("👁 需看图", "U")}
WHY = {"side_view": "侧身，正面规则无法测量", "low_visibility": "关键点被遮挡/不清晰", "out_of_video": "该拍不在视频内",
       "partly_observed": "观测不足，无法下结论"}


def _color(u):
    return "#9a9a9f" if u is None else f"hsl({int(120 * float(np.clip(u, 0, 1)))},55%,45%)"


def _sig(x):
    return 1 / (1 + np.exp(-x))


def calib_html(sc):
    if "teacher_pred" not in sc:
        return ""
    c = sc["calib"]; rows = sorted(c["contributions"], key=lambda r: -abs(r["contrib"]))
    mx = max(1e-6, max(abs(r["contrib"]) for r in rows))

    def bar(v):
        w = int(100 * abs(v) / mx)
        neg = f"<i style='display:block;height:12px;width:{w}%;background:var(--bad);border-radius:2px'></i>" if v < 0 else ""
        pos = f"<i style='display:block;height:12px;width:{w}%;background:var(--ok);border-radius:2px'></i>" if v > 0 else ""
        return (f"<div style='display:flex;align-items:center;height:14px'><div style='width:50%;display:flex;justify-content:flex-end'>{neg}</div>"
                f"<div style='width:50%'>{pos}</div></div>")
    bars = "".join(f"<tr><td>{html.escape(r['zh'])}</td><td class=mut>{r['value']:.2f}</td><td style='width:55%'>{bar(r['contrib'])}</td>"
                   f"<td>{r['contrib']:+.1f}</td></tr>" for r in rows)
    L = c["learned"]
    model = (f"可微规则打分（DRS）：规则判定换成光滑近似（锐度 β={L['beta']:.2f}），鲁棒度经 sigmoid(ρ/τ) 变成部分得分（τ={L['tau']:.2f}），"
             f"踩拍误差用高斯容差（σ={L['sigma_r'] * 1000:.0f} ms），再用非负权重组合（每项越好分越高）。"
             f"由 {c.get('n_train', '若干')} 段带老师评分的视频学习；区间为 jackknife+ 80% 预测区间（留一法实测覆盖率 {c['coverage'] * 100:.0f}%）。")
    rng = f"<span>80% 区间 {sc['teacher_lo']:.0f}–{sc['teacher_hi']:.0f} · 留一法平均误差 {c['loo_MAE']:.1f} 分</span>"
    return (f"<div class=card style='border-color:var(--acc)'><div class=kpis><div class=kpi><span>预测老师分（学习校准）</span><b>{sc['teacher_pred']:.0f}</b>"
            f"{rng}</div><div><p class=mut style='margin:0'>{model}下表是各项指标相对于训练集平均对预测分的贡献（基准 {c['base']:.1f} 分）。</p></div></div>"
            f"<table style='margin-top:8px'><tr><th>指标</th><th>取值</th><th>低于平均 ← → 高于平均</th><th>贡献</th></tr>{bars}</table></div>")


def build(out_dir: Path, rec: dict, rules: list, final: dict, verd: dict, fb: dict, vis: dict, pack_meta: dict,
          back_link: str | None = None):
    rep = Path(out_dir); sc = rec["scores"]; A = rec["alignment"]; T = A["T"]; counts = A["counts"]
    per = pack_meta["per_unit"]; n_units = pack_meta["n_units"]; unit = pack_meta.get("unit_zh", "八拍")
    doc = pack_meta.get("document", "规则文档")
    cs = {c["count"]: c for c in counts}; ev = {(e["rule_id"], e["count"]): e for e in rec["stl"]}
    ml = {int(k): v for k, v in rec.get("mllm", {}).items()}
    dur = rec["duration"]; rs, re_ = A["routine_start"], A["routine_end"]
    name = html.escape(rec["meta"].get("name", "routine"))
    per8, probs, unk, sections = {}, [], [], []
    for e8 in range(1, n_units + 1):
        inst = sorted([x for x in rules if x["eight"] == e8], key=lambda z: int(z["count"].split("-")[1]))
        rows, us = [], []
        for x in inst:
            key = (x["rule_id"], x["count"]); e = ev[key]; v = final[key]
            u = _sig(e["rho"] / 0.5) if e.get("rho") is not None else (1.0 if v == "T" else 0.0 if v == "F" else None)
            if u is not None:
                us.append(u)
            lab, cls = ICON[v]
            meas = (e.get("measured") or []) + [None] * 9
            mtxt = "<br>".join(html.escape(fmt(p)) + (f"<br><span class=mut style='white-space:nowrap'>实测 {m}</span>" if m is not None else "")
                               for p, m in zip(x["predicates"], meas)) or "—"
            f, vr = fb.get(key), vis.get(key)
            note = ""
            if f:
                note = f"<div class=fb><b>差别：</b>{html.escape(str(f.get('difference', '')))}</div><div class=fb><b>建议：</b>{html.escape(str(f.get('advice', '')))}</div>"
            elif vr:
                note = f"<div class=fb>{html.escape(str(vr.get('reason', '')))}</div>"
            elif v == "?":
                note = f"<span class=mut>{WHY.get(e.get('why'), '无法判断')}</span>"
            if v == "F":
                probs.append((u if u is not None else 0.0, x["count"], x["text"].strip(), f))
            if v == "?":
                unk.append((x["count"], x["text"].strip(), WHY.get(e.get("why"), "无法判断")))
            gif = f"gif/c{x['count']}.gif"
            gimg = f"<img class=cg loading=lazy src='{gif}' alt='{x['count']}'>" if (rep / gif).exists() else "<span class=mut>（不在视频内）</span>"
            src = x.get("source", {})
            rows.append(f"<tr><td><b>{x['count']}</b>{gimg}</td><td>{html.escape(x['text'].strip())}<br><span class=mut>{html.escape(str(src.get('document', src.get('pdf', doc))))} 第 {html.escape(str(src.get('pages', '?')))} 页"
                        f"{'（反面镜像）' if x.get('side') == 'back' else ''}</span></td><td class={cls}>{lab}</td><td>{mtxt}</td><td>{note}</td></tr>")
        lags = [cs[f"{e8}-{b}"]["delta"] for b in range(1, per + 1)]
        fc = [rec["form_per_count"][(e8 - 1) * per + b] for b in range(per)]; sims = [1 - c for c in fc if c is not None]
        per8[e8] = np.mean(us) if us else (np.mean(sims) if sims else None)
        lag = float(np.mean(lags))
        rtxt = "节奏准确" if abs(lag) <= T / 4 else f"整体{'慢' if lag > 0 else '快'}约 {abs(lag):.2f} 秒"
        summ = ml.get(e8, {}).get("summary", "")
        tbl = ("<table><tr><th>拍 / 动图</th><th>标准（原文）</th><th>判定</th><th>测量</th><th>说明与建议</th></tr>" + "".join(rows) + "</table>") if rows \
            else f"<p class=mut>文档对这个{unit}没有具体标准（过渡动作），按与标准示范的姿态相似度评价。</p>"
        g8 = f"gif/e{e8:02d}.gif"
        gimg = f"<img class=big loading=lazy src='{g8}' alt='第{e8}个{unit}动图'>" if (rep / g8).exists() else f"<p class=mut>该{unit}不在视频内</p>"
        sections.append(f"""<section class=card id=e{e8}><h2>第 {e8} 个{unit} <span class=tag>{rtxt}</span><span class=tag>相似度 {np.mean(sims) * 100 if sims else 0:.0f}%</span></h2>
<div class=e8><div>{gimg}<p class=mut>左：学员；右：标准示范。下方色条为 {per} 拍判定（绿=达标、红=未达标、黄=无法判断、灰=无规则），黑框为当前拍。</p></div>
<div>{('<p>' + html.escape(str(summ)) + '</p>') if summ else ''}{tbl}</div></div></section>""")
    tl = "".join(f'<a href="#e{e}" style="background:{_color(per8[e])}" title="第{e}个{unit}">{e}</a>' for e in range(1, n_units + 1))
    probs.sort(key=lambda z: z[0])
    top = "".join(f"<li><a href='#e{c.split('-')[0]}'><b>{c}</b></a> {html.escape(t)}" + (f"<br><span class=mut>{html.escape(str(f.get('advice', '')))}</span>" if f else "") + "</li>" for _, c, t, f in probs[:5])
    unk_html = "".join(f"<li>{c} {html.escape(t)} <span class=mut>（{w}）</span></li>" for c, t, w in unk) or "<li>无</li>"
    kp = lambda n, val, note: f"<div class=kpi><span>{n}</span><b>{val:.0f}</b><div class=bar><i style='width:{max(0, min(val, 100)):.0f}%'></i></div><span>{note}</span></div>"
    segs = []
    a0, a1 = max(rs, 0), min(re_, dur)
    if a0 > 0.05: segs.append(("准备", a0, "#9a9a9f"))
    segs.append((f"套路（{n_units} 个{unit}）", a1 - a0, "#3b5bdb"))
    if dur - a1 > 0.05: segs.append(("结束后", dur - a1, "#9a9a9f"))
    phases = "".join(f"<div style='flex:{w};background:{c}' title='{n}'>{n if w / dur > 0.06 else ''}</div>" for n, w, c in segs)
    th = [("start", "视频开始 0.0 s"), ("prep", "准备阶段"), ("r0", f"套路开始 {a0:.1f} s"), ("rmid", "套路中段"), ("rend", f"套路结束 {a1:.1f} s"), ("end", f"视频结束 {dur:.1f} s")]
    thumbs = "".join(f"<figure><img src='ph_{k}.jpg'><figcaption>{t}</figcaption></figure>" for k, t in th if (rep / f"ph_{k}.jpg").exists())
    warn = "" if rec["audio_corr"] >= pack_meta.get("min_corr", 0.3) else f"<div class=card style='border-color:var(--bad)'>⚠ 视频音轨与标准配乐的相关系数只有 {rec['audio_corr']:.2f}，可能不是同一首音乐或音乐被剪辑过，节拍定位与评分不可靠。</div>"
    cut = []
    if rs < 0: cut.append(f"视频开始时套路已进行了约 {-rs:.1f} 秒")
    if re_ > dur: cut.append(f"视频在套路结束前约 {re_ - dur:.1f} 秒截止")
    cut_html = f"<p class=mut>注意：{'；'.join(cut)}，缺失的拍不计分。</p>" if cut else ""
    back = f"<p class=mut><a href='{html.escape(back_link)}'>← 返回</a></p>" if back_link else ""
    page = f"""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{name} · 动作质量报告</title><style>{CSS}</style><main>
{back}<h1>{name} · {html.escape(pack_meta.get('title', ''))}动作质量报告</h1>
<p class=mut>{n_units} 个{unit} / {n_units * per} 拍 · 视频 {dur:.1f} 秒 · 套路区间 {a0:.1f}–{a1:.1f} 秒 · 规则 {len(rules)} 项逐拍检查 · 音乐同步偏移 {rec['offset']:+.2f} s（相关 {rec['audio_corr']:.2f}）</p>
{warn}
{calib_html(sc)}
<div class="card kpis">{kp('综合（规则机制）', sc['total'], '规则 50% · 节奏 25% · 相似度 25%')}{kp('规则达标度', sc['rule'], f"可判覆盖率 {sc['coverage'] * 100:.0f}%")}
{kp('节奏', sc['rhythm'], '踩准拍（误差 ≤ 1/4 拍）的比例')}{kp('动作相似度', sc['form'] if np.isfinite(sc['form']) else 0, '与标准示范的姿态相似度')}</div>
<div class=card><b>视频阶段</b>（由音乐同步自动定位）<div class=phases>{phases}</div><div class=thumbs>{thumbs}</div>{cut_html}</div>
<div class=card><b>各{unit}表现</b>（点击跳转；绿=好，红=需改进）<div class=tl style="margin-top:8px">{tl}</div></div>
<div class=card><b>最需要改进的 5 处</b><ol>{top or '<li>无明显问题</li>'}</ol></div>
{''.join(sections)}
<div class=card><b>无法判断的项目</b>（侧身、遮挡或出画，不计入扣分）<ul>{unk_html}</ul></div>
<p class=mut>说明：分数由 3D 姿态测量按规则计算（STL 鲁棒度）；文字说明（如有）由视觉大模型根据测量结果生成，只能引用测量值。规则来源：{html.escape(str(doc))}。本报告为训练参考，不是官方裁判评分。</p>
</main></html>"""
    (rep / "index.html").write_text(page, encoding="utf-8")
    return rep / "index.html"
