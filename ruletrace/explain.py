"""Optional MLLM step: judge visual-only requirements and write grounded feedback, one call per unit (eight-count).

The model receives the measured verdicts and values; it is told not to change them or to invent numbers.
It never produces the score.
"""
from __future__ import annotations

import cv2
import numpy as np

from .llm import LLMConfig, chat_json
from .predicates import UNIT_ZH, fmt

PROMPT_ZH = """你是健美操教练助手。下面是一名学员在【第 {unit} 个八拍】中有评分标准的各拍。
图片：上排是学员在各拍击拍时刻的画面，下排是标准示范（同一拍）。每格左上角标有拍号。

系统已经用 3D 姿态测量做了判定（"测量判定"），这些结论和数字是可信的，**不要修改、不要编造新的数字或单位**。
单位说明：角度单位是度；距离是"躯干长度的倍数"、脚间距是"髋宽的倍数"，都不是米或厘米。
"与水平面夹角"：正值表示朝上，负值表示朝下（+90 竖直向上，−90 竖直向下，0 水平）。
下面列出的是原文标准值；测量判定已按标准示范视频考虑了测量误差，所以实测值与原文数字略有差距时也可能判为达标。不要自己推算新的标准值，也不要提出原文没有的数值要求。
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
VERDICT_ZH = {"T": "达标", "F": "未达标", "?": "无法测量（遮挡/超出画面）", "visual": "需看图判断"}


def beat_lines(inst, ev):
    beats = sorted({x["count"] for x in inst}, key=lambda s: int(s.split("-")[1]))
    lines = []
    for cnt in beats:
        lines.append(f"【{cnt} 拍】")
        for x in inst:
            if x["count"] != cnt:
                continue
            e = ev[(x["rule_id"], cnt)]
            lines.append(f"- rule_id={x['rule_id']} 原文：{x['text'].strip()}")
            if x["predicates"]:
                meas = (e.get("measured") or []) + [None] * 9
                ms = "；".join(f"{fmt(p)}（实测 {m}{UNIT_ZH.get(p.get('signal'), '')}）" if m is not None else fmt(p)
                              for p, m in zip(x["predicates"], meas))
                lines.append(f"  测量判定={VERDICT_ZH[e['verdict']]}；{ms}")
            if x.get("visual"):
                lines.append(f"  【需看图判断】{x['visual']}")
    return beats, "\n".join(lines)


def explain_unit(unit, inst, ev, stu_tile, ex_tile, cfg: LLMConfig | None = None):
    """stu_tile(count) / ex_tile(count) -> BGR image of the performer / demonstration at that count's beat."""
    beats, text = beat_lines(inst, ev)
    def strip(fn):
        tiles = []
        for cnt in beats:
            im = fn(cnt).copy()
            cv2.putText(im, cnt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            tiles.append(im)
        return np.hstack(tiles)
    img = np.vstack([strip(stu_tile), strip(ex_tile)])
    try:
        return chat_json(PROMPT_ZH.format(unit=unit, beats=text), [cv2.imencode(".jpg", img)[1].tobytes()], cfg)
    except Exception as exc:  # explanations are optional; never fail the assessment because of them
        return {"error": str(exc)}
