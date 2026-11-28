"""Evaluate beat segmentation against frame-accurate anchors from the PDF screenshots (R05).

Each PDF demo photo is a player screenshot of R05 at the moment illustrating a rule.
Anchor = (global eight-count, beat, time in R05 seconds). Frame-accurate ones are HH:MM:SS:FF @30fps;
second-level ones only give floor(seconds) -> interval [s, s+1).
"""
import json, numpy as np
from common import ROOT

V = "R05"
FRAME = [  # (img id, global eight, beat, mm, ss, ff)
    (17, 10, 7, 0, 34, 22), (18, 11, 1, 0, 35, 15), (19, 11, 2, 0, 36, 4), (20, 12, 1, 0, 39, 5),
    (21, 12, 5, 0, 40, 28), (22, 12, 7, 0, 41, 20), (23, 17, 5, 0, 58, 3), (24, 17, 6, 0, 58, 18),
    (25, 18, 5, 1, 1, 15), (26, 18, 7, 1, 2, 12), (27, 21, 1, 1, 10, 11), (32, 24, 7, 1, 23, 11),
    (33, 24, 8, 1, 23, 18)]
SECOND = [(2, 2, 3, 5), (3, 2, 4, 5), (5, 3, 5, 9), (6, 3, 7, 10), (7, 3, 6, 9), (8, 4, 3, 11),
          (11, 4, 7, 13), (28, 21, 3, 71), (29, 21, 6, 72), (30, 23, 3, 78), (31, 23, 7, 80)]


def report(name, start_of):
    T = json.loads((ROOT / "outputs/s2_interval.json").read_text())["beat_period"]
    err = []
    print(f"--- {name}")
    for im, e, b, mm, ss, ff in FRAME:
        gt = mm * 60 + ss + ff / 30
        st = start_of(e, b)
        # the screenshot should fall inside [start, start + T); signed error to the count centre
        d = gt - (st + T / 2); err.append(d)
        print(f"  img{im:02d} {e:2d}-{b} gt={gt:6.2f}  count=[{st:6.2f},{st+T:6.2f})  {'IN ' if st <= gt < st + T else 'OUT'}  d={d:+.2f}")
    err = np.array(err)
    inside = np.mean(np.abs(err) <= T / 2)
    hits2 = sum(1 for im, e, b, s in SECOND if (start_of(e, b) < s + 1) and (start_of(e, b) + T > s))
    print(f"  frame anchors: {inside*100:.0f}% inside the predicted count, MAE to centre {np.abs(err).mean():.3f}s, "
          f"bias {err.mean():+.3f}s; second-level anchors consistent: {hits2}/{len(SECOND)}")


def main():
    I = json.loads((ROOT / "outputs/s2_interval.json").read_text())
    T, s0 = I["beat_period"], I["videos"][V]["routine_start"]
    report("S2 music grid only (beat-centred counts)", lambda e, b: s0 + ((e - 1) * 8 + b - 1) * T - T / 2)
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())["videos"][V]["counts"]
    idx = {c["count"]: c for c in A}
    report("S3 aligned", lambda e, b: idx[f"{e}-{b}"]["start"])


if __name__ == "__main__":
    main()
