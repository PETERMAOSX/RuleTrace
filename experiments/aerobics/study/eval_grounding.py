"""Grounding audit of MLLM feedback: every number in the generated text must appear in the prompt
(measured values or rule targets); physical units the system never provides (m, cm, 米, 厘米, 秒) are flagged."""
import json, re, sys
from pathlib import Path
from common import ROOT

NUM = re.compile(r"(?<![\d°度%])-?\d+(?:\.\d+)?")  # a hyphen right after a number/unit is a range dash, not a sign
BAD_UNIT = re.compile(r"\d\s*(?:m\b|cm\b|米|厘米|毫米|公分)")


def audit(model="qwen3.8_v3"):
    tot = dict(texts=0, numbers=0, unsupported=0, bad_unit=0)
    examples = []
    for f in sorted((ROOT / "outputs/s5b" / model).glob("*/e*.json")):
        d = json.loads(f.read_text())
        if "parse_error" in d:
            tot["parse_error"] = tot.get("parse_error", 0) + 1
            continue
        allowed = set(NUM.findall(d["prompt"]))
        pnums = [float(x) for x in allowed]
        allowed |= {str(i) for i in range(1, 29)} | {f"{e}-{b}" for e in range(1, 29) for b in range(1, 9)}
        fb, vc = d.get("feedback", []), d.get("visual_checks", [])
        bad = [x for x in list(fb) + list(vc) if not isinstance(x, dict)]
        tot["malformed"] = tot.get("malformed", 0) + len(bad); tot["calls"] = tot.get("calls", 0) + 1
        texts = [str(x.get("difference", "")) + " " + str(x.get("advice", "")) if isinstance(x, dict) else str(x) for x in fb]
        texts += [str(x.get("reason", "")) if isinstance(x, dict) else str(x) for x in vc] + [str(d.get("summary", ""))]
        for t in texts:
            tot["texts"] += 1
            t2 = re.sub(r"\d+-\d+", " ", t)  # count labels
            for n in NUM.findall(t2):
                tot["numbers"] += 1
                if n not in allowed and n.lstrip("-") not in allowed and n.rstrip("0").rstrip(".") not in allowed:
                    tot["unsupported"] += 1
                    x = float(n)
                    if any(abs(abs(x) - abs(m)) <= max(0.51, 0.01 * abs(m)) for m in pnums):
                        tot["rounded"] = tot.get("rounded", 0) + 1
                    else:
                        tot["invented"] = tot.get("invented", 0) + 1; examples.append((f.parent.name, f.stem, n, t[:70]))
            if BAD_UNIT.search(t):
                tot["bad_unit"] += 1; examples.append((f.parent.name, f.stem, "UNIT", t[:60]))
    N = max(tot["numbers"], 1)
    print(tot, f"strict unsupported {tot['unsupported']/N*100:.1f}% | after rounding tolerance: invented {tot.get('invented',0)/N*100:.1f}%")
    for e in examples[:12]:
        print("  ", e)
    return tot


if __name__ == "__main__":
    audit(*(sys.argv[1:] or []))
