"""S4: compile the rule PDF into predicate-library rules with an MLLM (qwen3.8 via Ollama).

The model sees: the predicate library spec, the PDF text of one combination, and that
combination's page images (screenshots with yellow annotations). It must output only the
FRONT side; reverse sides are generated deterministically by L/R mirroring (s4_expand.py).
Raw outputs are cached for reproducibility.
"""
import os, argparse, base64, json, re, subprocess, time
from pathlib import Path
import requests
from common import ROOT

PDF = os.path.join(os.environ.get("AQA_DATA", "data"), "完整动作标准.pdf")
COMBOS = {1: (1, 7), 2: (8, 12), 3: (13, 14), 4: (15, 18)}  # combination -> PDF page range

PROMPT = """你是健美操评分规则的编译器。把下面这段动作标准原文，逐条翻译成"谓词库"中的可执行规则。

【谓词库说明】
{lib}

【输出要求】
只输出 JSON：{{"items":[ ... ]}}，每个元素：
{{
 "eight": 第几个八拍(该组合内 1-4),
 "beats": [适用的拍号, 如 "第1-3拍" 写 [1,2,3]；"第5、7拍" 写 [5,7]],
 "part": "arm"|"leg"|"shoulder"|"whole",
 "text": "该条原文（逐字摘录）",
 "temporal": "F" 或 "G",
 "predicates": [谓词, ...]（可量化部分；同一条里多个要求都要写，彼此为"且"关系）,
 "visual": "姿态信号表达不了、需要看图判断的要求；没有则为空字符串",
 "ambiguity": "原文含糊之处（如未说明哪只手、'90°'指关节内角还是与地面夹角）；没有则为空字符串"
}}
规则：
1. 只写原文明确提到的要求，不要补充原文没有的标准；不要猜测阈值，tol 一律填 null，除非原文给出范围。
2. "与地面平行" → elev ≈ 0；"与地面垂直"/"上举" → elev ≈ 90；"下垂" → elev ≈ -90；"斜上 45°" → elev ≈ 45；"斜下 45°" → elev ≈ -45；"与垂直线成 45°" 向下时 → elev ≈ -45。
3. "大臂小臂 90°夹角" → joint(肘) ≈ 90；"两臂夹角 90°" → between(L_arm, R_arm) ≈ 90；"肘关节与地面平行" → elev(上臂) ≈ 0。
4. "叉腰" → dist(手腕, 同侧 waist) ≤ 0.35；"并拢" → feet_sep ≤ 0.6；"开立" → feet_sep ≥ 1.2；"直立" → joint(膝) ≥ 165；"微弯" → joint(膝) 介于 140~170（用两个谓词 ge/le）；"吸腿时大腿与地面平行" → elev(该侧大腿) ≈ 0；"提肩" → shoulder_lift(该侧) ≥ 0.05。
5. 原文"第X拍与第Y拍相同、方向相反"：照抄第 Y 拍的谓词并左右互换，在 ambiguity 中注明"由第Y拍镜像得到"。
6. 只处理"正面左侧动作"部分；"反面右侧动作 与正面…方向相反"这类句子不要展开。
7. 图片是该组合的示范截图（黄线标出关键部位），只用来帮助理解原文，不要从图中凭空增加规则。

【原文：第 {combo} 个组合动作】
{text}
"""


def page_text(a, b):
    return subprocess.run(["pdftotext", "-f", str(a), "-l", str(b), "-layout", PDF, "-"],
                          capture_output=True, text=True).stdout


def page_images(a, b, out):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftoppm", "-jpeg", "-r", "80", "-f", str(a), "-l", str(b), PDF, str(out / "p")], check=True)
    return sorted(out.glob("p-*.jpg"))


def call(model, prompt, images, url):
    msg = {"role": "user", "content": prompt,
           "images": [base64.b64encode(p.read_bytes()).decode() for p in images]}
    r = requests.post(f"{url}/api/chat", json=dict(model=model, messages=[msg], stream=False, think=False,
                      format="json", options=dict(temperature=float(os.environ.get("T", "0")), seed=int(os.environ.get("SEED", "0")), num_ctx=32768)), timeout=1800)
    r.raise_for_status()
    return r.json()["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8"); ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--no_images", action="store_true")
    a = ap.parse_args()
    lib = (ROOT / "rules/predicate_library.md").read_text()
    tag = a.model.replace(":", "_") + ("_textonly" if a.no_images else "") + "_e1_s" + os.environ.get("SEED", "0")
    out = ROOT / "outputs/s4" / tag; out.mkdir(parents=True, exist_ok=True)
    allitems = []
    for combo, (p0, p1) in COMBOS.items():
        text = page_text(p0, p1)
        imgs = [] if a.no_images else page_images(p0, p1, out / f"pages_c{combo}")
        t0 = time.time()
        raw = call(a.model, PROMPT.format(lib=lib, combo=combo, text=text), imgs, a.url)
        (out / f"raw_combo{combo}.txt").write_text(raw)
        try:
            items = json.loads(raw)["items"]
        except Exception:
            items = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))["items"]
        for it in items:
            it["combo"] = combo
        allitems += items
        print(f"combo {combo}: {len(items)} items, {time.time()-t0:.0f}s", flush=True)
    (out / "compiled_front.json").write_text(json.dumps(allitems, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
