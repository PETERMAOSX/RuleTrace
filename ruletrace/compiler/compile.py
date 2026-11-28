"""Compile a rule document (PDF) into front-side predicate-library items with a vision-language model.

The model sees the predicate library, the text of one section and that section's page images. It writes only the
front (left) side; mirrored sides are generated deterministically by `expand`. Raw replies are cached.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from ..llm import LLMConfig, chat_json
from ..predicates import validate
from .prompts import COMPILE_ZH

LIB_ZH = Path(__file__).with_name("predicate_library_zh.md")


def page_text(pdf, a, b) -> str:
    return subprocess.run(["pdftotext", "-f", str(a), "-l", str(b), "-layout", str(pdf), "-"],
                          capture_output=True, text=True, check=True).stdout


def page_images(pdf, a, b, out: Path, dpi=80) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftoppm", "-jpeg", "-r", str(dpi), "-f", str(a), "-l", str(b), str(pdf), str(out / "p")], check=True)
    return sorted(out.glob("p-*.jpg"))


def compile_document(pdf, sections: dict, out_dir, cfg: LLMConfig | None = None, use_images=True,
                     prompt=COMPILE_ZH, library=LIB_ZH) -> list[dict]:
    """sections: {section_id: [first_page, last_page]}. Writes raw replies + compiled_front.json into out_dir."""
    cfg = cfg or LLMConfig()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    lib = Path(library).read_text(encoding="utf-8")
    items = []
    for sec, (p0, p1) in sections.items():
        text = page_text(pdf, p0, p1)
        imgs = page_images(pdf, p0, p1, out / f"pages_{sec}") if use_images else []
        t0 = time.time()
        res = chat_json(prompt.format(lib=lib, section=sec, text=text), [p.read_bytes() for p in imgs], cfg)
        (out / f"raw_{sec}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        got = res.get("items", [])
        for it in got:
            it["section"] = str(sec)
            it["problems"] = [e for i, p in enumerate(it.get("predicates", [])) for e in validate(p, f"predicates[{i}]")]
        items += got
        print(f"section {sec}: {len(got)} items in {time.time() - t0:.0f}s", flush=True)
    (out / "compiled_front.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return items
