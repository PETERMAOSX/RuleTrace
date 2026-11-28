"""MLLM rule compiler for the cross-dataset rule documents (PDF -> STL predicates), and auto-grading against the audited rules.
Usage: python compile_xds.py <rules.pdf> <audited.json> <out_dir> [--model qwen3.8:latest] [--sport key]"""
import os, argparse, json, re, subprocess, time, os
from pathlib import Path
import requests
ap = argparse.ArgumentParser(); ap.add_argument("pdf"); ap.add_argument("audited"); ap.add_argument("out")
ap.add_argument("--model", default="qwen3.8:latest"); ap.add_argument("--url", default="http://127.0.0.1:11434")
a = ap.parse_args()
LIB = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "signal_library_xds.md")).read()
PROMPT = """你是体育动作评分规则的编译器。把下面这份执行评价标准里的每一条要求，翻译成"信号库"中的可执行判定条件。
【信号库】
{lib}
【输出要求】只输出 JSON：{{"items":[{{"rule_id": 原文编号, "phase": 原文阶段, "temporal": "F"|"G", "predicates": [谓词,...], "visual": "信号库无法表达的部分，没有则空"}}, ...]}}
规则：只用原文给出的阈值；原文“某一时刻”→F，“全程”→G；多个要求为“且”关系；原文说“或”的两组条件写成 {{"any_of": [[...],[...]]}}。
【原文】
{text}"""
text = subprocess.run(["pdftotext", "-layout", a.pdf, "-"], capture_output=True, text=True).stdout
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
r = requests.post(f"{a.url}/api/chat", json=dict(model=a.model, stream=False, think=False, format="json",
                  options=dict(temperature=float(os.environ.get("T", "0")), seed=int(os.environ.get("SEED", "0")), num_ctx=32768),
                  messages=[{"role": "user", "content": PROMPT.format(lib=LIB, text=text)}]), timeout=1800).json()
raw = r["message"]["content"]; (out / f"raw_{a.model.replace(':', '_')}_s{os.environ.get('SEED','0')}.txt").write_text(raw)
items = json.loads(raw)["items"]
# ---- grade against audited rules
A = json.load(open(a.audited))
aud = {}
if "rules" in A:
    aud = {r["rule_id"]: r for r in A["rules"]}
else:
    for sp in A["sports"].values():
        for r in sp.get("rules", []): aud[r["rule_id"]] = r
def preds(r):
    if "predicates_any" in r: return [sorted((p["signal"], p["op"], float(p["value"])) for p in g) for g in r["predicates_any"]]
    return [sorted((p["signal"], p["op"], float(p["value"])) for p in r.get("predicates", []) if "signal" in p)]
grade = {}
for it in items:
    rid = str(it.get("rule_id")); 
    if rid not in aud: continue
    gold = preds(aud[rid])
    ps = it.get("predicates", [])
    if ps and isinstance(ps[0], dict) and "any_of" in ps[0]:
        got = [sorted((p["signal"], p["op"], float(p["value"])) for p in g) for g in ps[0]["any_of"]]
    else:
        got = [sorted((p.get("signal"), p.get("op"), float(p.get("value", 0))) for p in ps if isinstance(p, dict) and "signal" in p)]
    same_sig = [[(s, o) for s, o, _ in g] for g in gold] == [[(s, o) for s, o, _ in g] for g in got]
    exact = same_sig and all(abs(x[2] - y[2]) < 1e-6 for g1, g2 in zip(gold, got) for x, y in zip(g1, g2))
    grade[rid] = dict(exact=bool(exact), structure=bool(same_sig), temporal_ok=it.get("temporal") == aud[rid]["temporal"], got=got)
summ = dict(model=a.model, n_audited=len(aud), n_output=len(items), exact=sum(g["exact"] for g in grade.values()),
            structure=sum(g["structure"] for g in grade.values()), temporal=sum(g["temporal_ok"] for g in grade.values()),
            missing=sorted(set(aud) - set(grade)), seconds=round(time.time() - t0))
json.dump(dict(summary=summ, grade=grade, items=items), open(out / f"compiled_{a.model.replace(':', '_')}_s{os.environ.get('SEED','0')}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False))
