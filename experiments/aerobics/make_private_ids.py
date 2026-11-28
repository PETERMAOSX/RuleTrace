"""Run once on the data machine (never publish its outputs): give every recording a sequential id R01..Rnn,
write the private grade table, and create id-named links to the original files so the scripts below find them.

    python make_private_ids.py --videos $AQA_DATA/GY_DATABASE/videos_30fps_720p --out $AQA_DATA/aqa_v2
Original names have the form <prefix>_<number>_<grade>.mp4; the id keeps the number (e.g. X_005_87 -> R05).
"""
import argparse
import csv
import os
import re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--videos", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--links", help="folder for R??.mp4 links (default: <videos>_ids)")
    a = ap.parse_args()
    vids = sorted(Path(a.videos).glob("*.mp4")); links = Path(a.links or str(a.videos).rstrip("/") + "_ids"); links.mkdir(exist_ok=True)
    rows = []
    for v in vids:
        m = re.match(r".*_(\d+)_(\d+)$", v.stem)
        if not m:
            continue
        rid = f"R{int(m.group(1)):02d}"; rows.append((rid, m.group(2), v.stem))
        if not (links / f"{rid}.mp4").exists():
            os.symlink(v.resolve(), links / f"{rid}.mp4")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "grades.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["recording", "grade", "original_name"]); w.writerows(rows)
    print(f"{len(rows)} recordings -> {out / 'grades.csv'} (private) and links in {links}")


if __name__ == "__main__":
    main()
