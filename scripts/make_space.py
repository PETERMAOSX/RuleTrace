"""Assemble a ready-to-push Hugging Face Space (or ModelScope Studio) folder:

    python scripts/make_space.py --pack packs/aerobics_v1 --out space/
    cd space && git init && git remote add origin https://huggingface.co/spaces/<user>/<name> && git add . && git commit -m init && git push

The Space contains the app, the ruletrace package and ONE choreography pack. Check the pack's licence and consent
(docs/PRIVACY.md) before pushing: anything in it becomes public with the Space.
"""
import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, action="append", help="pack folder(s) to include")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(REPO / "ruletrace", out / "ruletrace", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(REPO / "demo" / "app.py", out / "app.py")
    for f in ("requirements.txt", "packages.txt"):
        shutil.copy(REPO / "demo" / f, out / f)
    shutil.copy(REPO / "demo" / "SPACE_README.md", out / "README.md")
    shutil.copy(REPO / "LICENSE", out / "LICENSE")
    for p in a.pack:
        p = Path(p)
        shutil.copytree(p, out / "packs" / p.name, ignore=shutil.ignore_patterns("_work", "*.wav"))
    # app.py looks for ruletrace/ next to it and packs/ via RULETRACE_PACKS (default: ../packs) -> point it here
    app = (out / "app.py").read_text().replace('ROOT.parent / "packs"', 'ROOT / "packs"').replace(
        "sys.path.insert(0, str(ROOT.parent))", "sys.path.insert(0, str(ROOT))")
    (out / "app.py").write_text(app)
    big = [f for f in out.rglob("*") if f.is_file() and f.stat().st_size > 10 * 2**20]
    print("space folder:", out, "| files > 10 MB (need git-lfs):", [str(f) for f in big] or "none")


if __name__ == "__main__":
    main()
