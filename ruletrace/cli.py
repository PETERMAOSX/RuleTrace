"""Command line: `ruletrace analyze | check-pack | build-pack | compile | expand`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _progress(stage, p, msg=""):
    print(f"[{p * 100:5.1f}%] {stage} {msg}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ruletrace")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="assess one recording against a choreography pack")
    a.add_argument("video"); a.add_argument("--pack", required=True); a.add_argument("--out", required=True)
    a.add_argument("--mllm", action="store_true", help="add MLLM visual checks + feedback (see ruletrace.llm for configuration)")
    a.add_argument("--stride", type=int, default=2, help="run pose on every k-th frame (2 = 15 fps for 30 fps input)")
    a.add_argument("--media", choices=["video", "skeleton"], default="video", help="'skeleton' renders the performer as a stick figure")
    a.add_argument("--no-gifs", action="store_true")
    a.add_argument("--pose", help="reuse a pose track (.npz) already extracted from this video")

    c = sub.add_parser("check-pack", help="validate a choreography pack"); c.add_argument("pack")

    b = sub.add_parser("build-pack", help="build a pack from recordings of the routine")
    b.add_argument("--out", required=True); b.add_argument("--ref", required=True, help="reference recording (music clock)")
    b.add_argument("--exemplar", required=True, help="demonstration recording the rule document was made from")
    b.add_argument("--recordings", nargs="+", default=[], help="more recordings for the consensus template")
    b.add_argument("--rules", required=True, help="expanded rule instances (json)")
    b.add_argument("--units", type=int, required=True); b.add_argument("--per-unit", type=int, default=8)
    b.add_argument("--approx-period", type=float, default=0.44); b.add_argument("--title", default="")
    b.add_argument("--copy-exemplar-video", action="store_true")
    b.add_argument("--n-lag", type=int, default=32, help="beats spanned by the long-lag tempo estimate (shorter for short songs)")

    k = sub.add_parser("compile", help="compile a rule PDF with a vision-language model")
    k.add_argument("pdf"); k.add_argument("--sections", required=True, help='json, e.g. {"1":[1,7],"2":[8,12]}')
    k.add_argument("--out", required=True); k.add_argument("--no-images", action="store_true")

    e = sub.add_parser("expand", help="apply audit corrections and expand compiled items to per-count instances")
    e.add_argument("compiled"); e.add_argument("--layout", required=True, help="json file: section -> {pages, front, back}")
    e.add_argument("--corrections"); e.add_argument("--document", default="rules.pdf"); e.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        from .pipeline import analyze
        rec = analyze(args.video, args.pack, args.out, use_mllm=args.mllm, stride=args.stride, media=args.media,
                      make_gifs=not args.no_gifs, pose_npz=args.pose, progress=_progress)
        print(json.dumps(rec["scores"], ensure_ascii=False, indent=1, default=float))
        print("report:", Path(args.out) / "report" / "index.html")
    elif args.cmd == "check-pack":
        from .pack import Pack
        errs = Pack(args.pack).check()
        print("\n".join(errs) if errs else "pack ok"); sys.exit(1 if errs else 0)
    elif args.cmd == "build-pack":
        from .build import build_pack
        build_pack(args.out, args.ref, args.recordings, args.exemplar, args.rules, args.units, args.per_unit,
                   args.approx_period, args.title, copy_exemplar_video=args.copy_exemplar_video, n_lag=args.n_lag)
    elif args.cmd == "compile":
        from .compiler.compile import compile_document
        compile_document(args.pdf, json.loads(args.sections), args.out, use_images=not args.no_images)
    elif args.cmd == "expand":
        from .compiler.expand import apply_corrections, expand
        items = json.loads(Path(args.compiled).read_text(encoding="utf-8"))
        corr = json.loads(Path(args.corrections).read_text(encoding="utf-8")) if args.corrections else {}
        items, log = apply_corrections(items, corr)
        inst = expand(items, json.loads(Path(args.layout).read_text()), args.document)
        Path(args.out).write_text(json.dumps(dict(n_items=len(items), n_instances=len(inst), corrections=log, instances=inst),
                                             ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(items)} items -> {len(inst)} instances")


if __name__ == "__main__":
    main()
