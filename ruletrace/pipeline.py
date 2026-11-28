"""End-to-end assessment of one recording against a choreography pack.

transcode -> audio sync to the reference track -> whole-body pose -> music grid + Viterbi lag alignment
-> STL evaluation of the frozen rules (gated, three-valued) -> form vs. exemplar -> optional MLLM visual checks and
feedback -> component scores (+ optional learned DRS calibration) -> GIF clips -> HTML report + result.json
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, grounding, pose as posemod, scoring, stl
from .pack import Pack
from .signals import load_signals, signals_from_pose

Progress = Callable[..., None]


def transcode(src, dst, height=720, fps=30):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"scale=-2:{height},fps={fps}", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "128k", str(dst)], check=True)


def analyze(video, pack: Pack | str, out_dir, *, name: str | None = None, use_mllm=False, llm_cfg=None,
            pose_model=None, pose_mode="balanced", pose_npz=None, stride=2, media="video", make_gifs=True, progress: Progress = lambda stage, p, msg="": None):
    """Assess `video` and write result.json + report/index.html into `out_dir`. Returns the result dict.

    media: "video" shows the performer's frames in the report; "skeleton" renders only the pose (privacy mode).
    """
    pack = pack if isinstance(pack, Pack) else Pack(pack)
    out = Path(out_dir); work = out / "work"; rep = out / "report"
    work.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)
    name = name or Path(video).stem
    vid = work / "video.mp4"

    progress("转码", 0.02, "统一为 30 fps / 720p"); transcode(video, vid)
    progress("音频同步", 0.06, "与标准配乐的起音包络做互相关")
    try:
        y = audio.load_audio(vid, work)
    except Exception as exc:
        raise ValueError("视频没有可用的音轨：RuleTrace 需要原始配乐来定位每一拍 / the video has no usable audio track") from exc
    if len(y) < audio.SR * 5:
        raise ValueError("音轨太短 / audio track too short")
    off, corr, _ = audio.sync_to_reference(pack.ref_envelope, y, pack.hop, pack.sr)
    dur = len(y) / audio.SR
    if corr < pack.min_corr:
        progress("音频同步", 0.07, f"警告：与标准配乐的相关系数只有 {corr:.2f}，可能不是同一首音乐")

    npz = work / "pose.npz"
    if pose_npz:      # precomputed track of this video (same clock), e.g. from an earlier run
        import shutil
        shutil.copy(pose_npz, npz)
    else:
        progress("姿态估计", 0.08, "RTMW3D 全身 3D 姿态")
        posemod.extract(vid, npz, model=pose_model or posemod.get_model(pose_mode), stride=stride,
                        progress=lambda f: progress("姿态估计", 0.08 + 0.47 * f, f"已处理 {f * 100:.0f}% 帧"))
    P = dict(np.load(npz)); sig = signals_from_pose(P)

    progress("节拍对齐", 0.56, "音乐网格 + 滞后 HMM（Viterbi）")
    Tf, Tm = pack.template
    A = grounding.align_routine(sig, pack.routine_start_ref + off, pack.period, pack.n_counts, Tf, Tm, dur,
                                max_lag=pack.max_lag, lam=pack.lam, step=pack.step, per=pack.per_unit)
    counts = A["counts"]; cs = {c["count"]: c for c in counts}

    progress("规则检查", 0.62, "STL 鲁棒度 + 三值门控")
    R = pack.rules
    sg = stl.Signals(sig, P["k2d"].astype(float), hybrid=pack.hybrid, gate=pack.gate)
    STL = stl.evaluate(sg, R, counts); ev = {(e["rule_id"], e["count"]): e for e in STL}

    ex_pose, ex_counts = pack.exemplar_pose, pack.exemplar_counts
    if ex_pose is not None and ex_counts is not None:
        ex_sig = signals_from_pose(ex_pose)
        form, form_c = scoring.form_vs_exemplar(sig, counts, ex_sig, ex_counts, pack.period)
    else:   # no exemplar: similarity to the consensus template
        form_c = np.array([np.nan if c["status"] == "out_of_video" or c["cost"] is None else c["cost"] for c in counts])
        form = float(100 * (1 - np.nanmean(form_c))) if np.isfinite(form_c).any() else float("nan")

    from .report.media import SkeletonSource, VideoSource, bbox_track, tile, unit_gifs
    stu = ((VideoSource(vid) if media == "video" else SkeletonSource(P)), bbox_track(P))
    if ex_pose is not None:
        ex = ((VideoSource(pack.exemplar_video, pack.meta.get("exemplar_pose_height")) if pack.exemplar_video else SkeletonSource(ex_pose)),
              bbox_track(ex_pose))
        cs_ex = {c["count"]: c for c in ex_counts}
    else:
        ex, cs_ex = None, None

    ml = {}
    if use_mllm:
        from .explain import explain_unit
        from .llm import LLMConfig
        cfg = llm_cfg or LLMConfig()
        units = sorted({x["eight"] for x in R})
        for k, u in enumerate(units):
            progress("大模型解释", 0.65 + 0.2 * k / len(units), f"第 {u} 个单元")
            exf = (lambda cnt: tile(ex, cs_ex[cnt]["beat_time"])) if ex else (lambda cnt: np.full((250, 150, 3), 40, np.uint8))
            ml[u] = explain_unit(u, [x for x in R if x["eight"] == u], ev, lambda cnt: tile(stu, cs[cnt]["beat_time"]), exf, cfg)
    vis = {(c.get("rule_id"), c.get("count")): c for d in ml.values() for c in d.get("visual_checks", []) if isinstance(c, dict)}
    fb = {(c.get("rule_id"), c.get("count")): c for d in ml.values() for c in d.get("feedback", []) if isinstance(c, dict)}
    final = scoring.final_verdicts(R, STL, vis)
    sc = scoring.component_scores(STL, final, counts, form, pack.period, len(R), pack.weights, pack.rule_temperature)

    if pack.drs:
        progress("学习校准", 0.86, "可微规则打分（DRS）+ jackknife+ 区间")
        from .drs.atoms import routine_record
        from .drs.infer import score_routine
        sc.update(score_routine(pack.drs, routine_record(sg, R, STL, counts, list(form_c), pack.period)))

    order = {"F": 3, "?": 2, "visual": 1, "T": 0}
    verd = {}
    for (rid, cnt), v in final.items():
        if cnt not in verd or order[v] > order[verd[cnt]]:
            verd[cnt] = v

    if make_gifs and ex is not None:
        import cv2
        (rep / "gif").mkdir(exist_ok=True)
        for u in range(1, pack.n_units + 1):
            progress("生成动图", 0.87 + 0.1 * (u - 1) / pack.n_units, f"第 {u} 个单元")
            if cs[f"{u}-1"]["status"] == "out_of_video" and cs[f"{u}-{pack.per_unit}"]["status"] == "out_of_video":
                continue
            unit_gifs(rep / "gif", stu, ex, u, cs, cs_ex, verd,
                      sorted({x["count"] for x in R if x["eight"] == u}, key=lambda s_: int(s_.split("-")[1])), per=pack.per_unit)
        rs, re_ = max(A["routine_start"], 0), min(A["routine_end"], dur)
        for k, t in (("start", 0.3), ("prep", rs / 2 if rs > 1 else 0.3), ("r0", rs + 0.2), ("rmid", (rs + re_) / 2),
                     ("rend", re_ - 0.3), ("end", dur - 0.3)):
            fr = stu[0].at(max(t, 0))
            cv2.imwrite(str(rep / f"ph_{k}.jpg"), cv2.resize(fr, (int(fr.shape[1] * 150 / fr.shape[0]), 150)), [cv2.IMWRITE_JPEG_QUALITY, 80])

    progress("生成报告", 0.97, "")
    rec = dict(meta=dict(name=name, pack=pack.name, media=media), offset=off, audio_corr=corr, duration=dur, scores=sc,
               alignment=A, stl=STL, mllm={str(k): v for k, v in ml.items()},
               form_per_count=[None if np.isnan(x) else float(x) for x in form_c])
    (out / "result.json").write_text(json.dumps(rec, ensure_ascii=False, default=float), encoding="utf-8")
    from .report.html import build
    build(rep, rec, R, final, verd, fb, vis, dict(per_unit=pack.per_unit, n_units=pack.n_units, title=pack.title,
                                                  unit_zh=pack.unit_name.get("zh", "八拍"), document=pack.document.get("name", "规则文档"),
                                                  min_corr=pack.min_corr))
    progress("完成", 1.0, "")
    return rec
