"""Collect every number/figure input the paper needs into outputs/paper_data.json (single source of truth)."""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from common import ROOT

def J(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None

def b0(tag):
    d = ROOT / f"outputs/base_mllm_direct{tag}"
    if not d.exists(): return None
    out, hist = {}, Counter()
    for v in sorted(x.name for x in d.iterdir()):
        sc = [json.loads(f.read_text()).get("score") for f in (d / v).glob("e*.json")]
        sc = [s for s in sc if isinstance(s, (int, float))]
        hist.update(sc)
        if len(sc) == 28: out[v] = float(np.mean(sc))
    return dict(per_video=out, hist={str(k): v for k, v in sorted(hist.items())})

# B0 model panel: (tag, display name, vendor, size, release)
PANEL = [("", "Qwen3.8", "Alibaba", "27B", "2026"), ("_qwen35_122b", "Qwen3.5", "Alibaba", "122B-A10B", "2026"),
         ("_qwen3_vl_32b", "Qwen3-VL", "Alibaba", "32B", "2025"), ("_qwen2_5vl_72b", "Qwen2.5-VL", "Alibaba", "72B", "2025"),
         ("_gemma4_26b", "Gemma 4", "Google", "26B-A4B", "2026"), ("_muse_glimmer_30b", "Muse Glimmer", "Meta", "30B", "2026"),
         ("_mistral_small3_2_24b", "Mistral Small 3.2", "Mistral", "24B", "2025"), ("_minicpm_v4_5_8b", "MiniCPM-V 4.5", "OpenBMB", "8B", "2025"),
         ("_lfm3_vl_2b", "LFM3-VL", "Liquid AI", "2B", "2026")]


def b0_full(tag):
    d = ROOT / f"outputs/base_mllm_direct{tag}"
    if not d.exists(): return None
    per, hist, n_all, n_ok, secs = {}, Counter(), 0, 0, []
    for v in sorted(x.name for x in d.iterdir()):
        js = [json.loads(f.read_text()) for f in sorted((d / v).glob("e*.json"))]
        n_all += len(js); secs += [j.get("seconds", np.nan) for j in js]
        sc = [j.get("score") for j in js]; sc = [s for s in sc if isinstance(s, (int, float)) and 0 <= s <= 100]
        n_ok += len(sc); hist.update(sc)
        if len(js) == 28 and len(sc) >= 20: per[v] = float(np.mean(sc))
    return dict(per_video=per, hist={str(k): v for k, v in sorted(hist.items())}, n_calls=n_all, n_valid=n_ok,
                sec_per_call=float(np.nanmedian(secs)) if secs else None)


def compiler():
    ex = J("outputs/eval_compiler.json") or {}
    e2e = {}
    txt = (ROOT / "outputs/compile_e2e.txt")
    if txt.exists():
        for line in txt.read_text().splitlines():
            m = re.match(r"(\S+)\tSRCC\(teacher, pass rate\) = ([\d.-]+) \| SRCC\(teacher, mean robustness\) = ([\d.-]+)", line)
            if m: e2e[m.group(1)] = dict(pass_rate=float(m.group(2)), robust=float(m.group(3)))
    shuf = []
    t2 = ROOT / "outputs/control_shuffle.txt"
    if t2.exists():
        shuf = [float(x) for x in re.findall(r"mean robustness\) = ([\d.-]+)", t2.read_text())]
    return dict(exact={k: dict(exact=v["exact"], n_ref=v["n_ref"], n_cand=v["n_cand"], missing=v["missing"], extra=v["extra"]) for k, v in ex.items()},
                e2e=e2e, shuffle_robust=shuf,
                failed=sorted(d.name for d in (ROOT / "outputs/s4").iterdir() if d.is_dir() and d.name not in ("imgs", "pages") and not (d / "compiled_front.json").exists()))

S = J("outputs/s6_scores.json")
I = J("outputs/s2_interval.json"); A = J("outputs/s3_alignment.json")
data = dict(
    scores=S["scores"], e1=S["e1"], weights=S["weights"],
    b0_qwen38=b0(""), b0_qwen35_122b=b0("_qwen35_122b"),
    b0_panel=[dict(tag=t, name=n, vendor=ve, size=sz, year=y, **(b0_full(t) or {})) for t, n, ve, sz, y in PANEL if b0_full(t)],
    compiler=compiler(),
    b0_nofmt={k: b0_full(t) for k, t in (("qwen38", "_nofmt_qwen38"), ("gemma4", "_nofmt_gemma4_26b")) if b0_full(t)},
    beat_period=I["beat_period"], routine_start_ref=I["routine_start_ref"], routine_end_ref=I["routine_end_ref"],
    lags={v: [c["delta"] for c in d["counts"]] for v, d in A["videos"].items()},
)
# frame-level anchors (PDF screenshots of R05)
sys.path.insert(0, str(ROOT / "src"))
from eval_pdf_anchors import FRAME, SECOND
cs = {c["count"]: c for c in A["videos"]["R05"]["counts"]}
data["anchors"] = [dict(img=i, count=f"{e}-{b}", gt=mm * 60 + ss + ff / 30, start=cs[f"{e}-{b}"]["start"], end=cs[f"{e}-{b}"]["end"],
                        beat=cs[f"{e}-{b}"]["beat_time"]) for i, e, b, mm, ss, ff in FRAME]
data["anchors_second"] = [dict(img=i, count=f"{e}-{b}", sec=s, start=cs[f"{e}-{b}"]["start"], end=cs[f"{e}-{b}"]["end"]) for i, e, b, s in SECOND]
(ROOT / "outputs/paper_data.json").write_text(json.dumps(data))
print("ok", len(data["scores"]), "videos; B0-122b:", None if not data["b0_qwen35_122b"] else len(data["b0_qwen35_122b"]["per_video"]))
