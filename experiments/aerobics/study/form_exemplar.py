"""Form component against the document exemplar (R05) instead of the label-free DBA consensus.
Uses the main alignment's count windows for every video; compares body-frame descriptors count by count."""
import json
import numpy as np
from scipy.stats import spearmanr
from common import ROOT, DUPS, grade
from posefeat import load_signals
from s3_align import descriptors, cost

EX = "R05"


def main():
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())
    T = A["beat_period"]
    def desc(v):
        st = np.array([c["start"] for c in A["videos"][v]["counts"]])
        return descriptors(load_signals(ROOT / f"outputs/s2_pose/{v}.npz"), st, T)
    Ef, Em = desc(EX)
    out = {}
    for v in A["videos"]:
        if v in DUPS or v == EX:
            continue
        F, m = desc(v)
        c, _ = cost(F, m, Ef, Em)
        ok = [cc["status"] != "out_of_video" for cc in A["videos"][v]["counts"]]
        c = np.where(ok, c, np.nan)
        out[v] = dict(form_ex=float(100 * (1 - np.nanmean(c))), per_count=[None if np.isnan(x) else round(float(x), 4) for x in c])
    vids = sorted(out); t = [grade(v) for v in vids]
    r = spearmanr(t, [out[v]["form_ex"] for v in vids])[0]
    r27 = spearmanr([x for v, x in zip(vids, t) if v != "R03"], [out[v]["form_ex"] for v in vids if v != "R03"])[0]
    print(f"form vs exemplar {EX}: n={len(vids)} SRCC {r:.3f}  (excluding R03 too, n={len(vids)-1}: {r27:.3f})")
    (ROOT / "outputs/s6_form_exemplar.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
