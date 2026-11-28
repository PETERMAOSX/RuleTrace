"""RuleTrace online demo (Gradio). Runs on Hugging Face Spaces, ModelScope Studio, or any machine with Docker.

    python demo/app.py                       # http://127.0.0.1:7860
    RULETRACE_PACKS=packs python demo/app.py

Privacy: the uploaded video and all intermediate files are deleted as soon as the report is built; reports are deleted
after RULETRACE_KEEP_MINUTES (default 60). Nothing is logged except timings.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))          # repo checkout: ruletrace/ next to demo/
from ruletrace.llm import LLMConfig  # noqa: E402
from ruletrace.pack import Pack  # noqa: E402
from ruletrace.pipeline import analyze  # noqa: E402

PACKS = Path(os.environ.get("RULETRACE_PACKS", ROOT.parent / "packs"))
JOBS = Path(os.environ.get("RULETRACE_JOBS", Path(tempfile.gettempdir()) / "ruletrace_jobs")); JOBS.mkdir(parents=True, exist_ok=True)
KEEP_MIN = float(os.environ.get("RULETRACE_KEEP_MINUTES", 60))
MAX_SECONDS = float(os.environ.get("RULETRACE_MAX_SECONDS", 240))
LLM = LLMConfig()
LLM_ON = bool(os.environ.get("RULETRACE_LLM_URL"))       # explanations only when an MLLM endpoint is configured


def examples() -> list[str]:
    """Example videos declared by packs (files.example_video), e.g. the demonstration recording."""
    out = []
    for d in packs().values():
        p = Pack(d).path("example_video")
        if p and p.exists():
            out.append(str(p))
    return out


def packs() -> dict[str, Path]:
    out = {}
    for p in sorted(PACKS.glob("*/pack.json")):
        try:
            out[Pack(p.parent).title or p.parent.name] = p.parent
        except Exception as exc:
            print("skip pack", p.parent, exc)
    return out


def janitor():
    while True:
        cutoff = time.time() - KEEP_MIN * 60
        for d in JOBS.iterdir():
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        time.sleep(300)


threading.Thread(target=janitor, daemon=True).start()


def duration(path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path)); n = cap.get(cv2.CAP_PROP_FRAME_COUNT); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return n / fps


def run(video, pack_title, speed, privacy, explain, progress=gr.Progress()):
    if not video:
        raise gr.Error("请先上传一段视频 / please upload a video")
    P = packs()
    if pack_title not in P:
        raise gr.Error("没有可用的动作包（choreography pack），请检查 RULETRACE_PACKS")
    if duration(video) > MAX_SECONDS:
        raise gr.Error(f"视频超过 {MAX_SECONDS:.0f} 秒，请裁剪后再上传")
    jid = uuid.uuid4().hex          # unguessable: the report is reachable only through this path
    job = JOBS / jid; job.mkdir()
    stride = {"快（7.5 fps）": 4, "标准（15 fps）": 2}[speed]
    t0 = time.time()
    try:
        rec = analyze(video, P[pack_title], job, name="我的视频", use_mllm=bool(explain and LLM_ON), llm_cfg=LLM,
                      stride=stride, media="skeleton" if privacy else "video",
                      progress=lambda stage, p, msg="": progress(p, desc=f"{stage} {msg}"))
    except Exception as exc:
        shutil.rmtree(job, ignore_errors=True)
        raise gr.Error(f"分析失败：{exc}")
    finally:
        shutil.rmtree(job / "work", ignore_errors=True)          # uploaded video, transcode, pose: gone
        if Path(video).name not in {Path(e).name for e in examples()}:   # keep cached example videos
            try:
                Path(video).unlink()
            except Exception:
                pass
    zp = job / "report.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in (job / "report").rglob("*"):
            z.write(f, f.relative_to(job / "report"))
    sc = rec["scores"]
    lines = [f"### 综合 {sc['total']:.0f}　·　规则 {sc['rule']:.0f}　·　节奏 {sc['rhythm']:.0f}　·　相似度 {sc['form']:.0f}",
             f"可判覆盖率 {sc['coverage'] * 100:.0f}%　·　音乐同步相关 {rec['audio_corr']:.2f}　·　用时 {time.time() - t0:.0f} 秒"]
    if "teacher_pred" in sc:
        lines.insert(1, f"**预测老师分 {sc['teacher_pred']:.0f}**（80% 区间 {sc['teacher_lo']:.0f}–{sc['teacher_hi']:.0f}）")
    if rec["audio_corr"] < 0.3:
        lines.append("⚠ 音乐与标准配乐不一致，结果不可靠。")
    url = f"/gradio_api/file={job / 'report' / 'index.html'}"
    frame = f"<iframe src='{url}' style='width:100%;height:1100px;border:1px solid #ddd;border-radius:10px'></iframe>"
    return "\n\n".join(lines), frame, str(zp)


INTRO = """# RuleTrace 动作质量评估 · 在线演示
上传一段**完整套路**的视频（与标准配乐相同的音乐、正面拍摄、全身入镜）。系统按规则文档逐拍检查动作，
每个判定都能追溯到文档原文和视频中的那一拍。分数由姿态测量按规则计算，大模型（如启用）只负责解释。

*Upload a full routine performed to the reference music, filmed from the front. Every verdict is traced to a sentence
of the rule document and an instant of the video.*

> 隐私：视频只用于本次分析，报告生成后立即删除原视频；报告 {keep} 分钟后自动删除。勾选「只显示骨架」时报告中不含视频画面。
"""

with gr.Blocks(title="RuleTrace demo") as demo:
    gr.Markdown(INTRO.format(keep=int(KEEP_MIN)))
    with gr.Row():
        with gr.Column(scale=1):
            video = gr.Video(label="视频 / video", sources=["upload"])
            names = list(packs())
            pack = gr.Dropdown(names, value=names[0] if names else None, label="动作包 / choreography pack")
            speed = gr.Radio(["标准（15 fps）", "快（7.5 fps）"], value="标准（15 fps）", label="姿态采样 / pose sampling")
            privacy = gr.Checkbox(value=False, label="报告中只显示骨架（不含视频画面） / skeleton-only report")
            explain = gr.Checkbox(value=LLM_ON, interactive=LLM_ON,
                                  label="大模型解释（需配置 RULETRACE_LLM_URL） / MLLM feedback" if not LLM_ON else "大模型解释 / MLLM feedback")
            go = gr.Button("开始分析 / analyse", variant="primary")
            if examples():
                gr.Examples(examples(), inputs=[video], label="示例：标准示范视频 / example: the demonstration")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            report = gr.HTML()
            dl = gr.File(label="下载完整报告（HTML + 动图） / download report")
    go.click(run, [video, pack, speed, privacy, explain], [summary, report, dl])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=int(os.environ.get("RULETRACE_CONCURRENCY", 1)), max_size=16)
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                server_port=int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", 7860))),
                allowed_paths=[str(JOBS)])
