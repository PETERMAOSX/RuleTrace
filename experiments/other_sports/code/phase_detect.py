"""Entry detection from the splash (white, unsaturated water) without step labels, validated on FineDiving step labels.
detect_entry(curve): first frame of the final rise of the splash curve (smoothed), i.e. where it first exceeds
base + 0.25 * (peak - base) going backwards from the peak; base = median of the first 40% of the clip.
Usage (validation): FD_ROOT=... python phase_detect.py <split> <out.json> [max_dives]"""
import json, os, sys
import numpy as np, cv2


def splash_curve_frames(frames):
    out = []
    for im in frames:
        h = im.shape[0]; hsv = cv2.cvtColor(im[h // 4:], cv2.COLOR_BGR2HSV)
        out.append(((hsv[..., 2] > 200) & (hsv[..., 1] < 50)).mean())
    return np.array(out)


def detect_entry(c):
    n = len(c); k = np.ones(3) / 3; s = np.convolve(np.r_[c[0], c, c[-1]], k, "valid")
    base = np.median(s[:max(3, int(0.4 * n))]); pk = int(np.argmax(s[int(0.3 * n):]) + int(0.3 * n))
    thr = base + 0.25 * (s[pk] - base); i = pk
    while i > 0 and s[i - 1] > thr: i -= 1
    return i, float(s[pk] - base)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dive_eval as E
    split, OUT = sys.argv[1:3]; MX = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    keys = [k for k in E.load(E.D + f"{split}_split.pkl") if "ynchron" not in k[0]][:MX]; res = []
    for key in keys:
        a, b = key; lab = E.FINE[key]["frames_labels"]; n = len(lab)
        e = np.where(lab == 36)[0]; t = np.where(lab <= 7)[0]
        if not len(e) or not len(t): continue
        c = E.splash_curve(f"{E.D}FINADiving_MTL_256s/{a}/{b}", n); d, amp = detect_entry(c)
        res.append(dict(key=f"{a}__{b}", n=n, entry=int(e[0]), takeoff_end=int(t[-1] + 1), det=int(d), amp=amp))
    err = np.array([r["det"] - r["entry"] for r in res]); fl = np.array([r["entry"] - r["takeoff_end"] for r in res])
    summ = dict(n=len(res), mae=float(np.abs(err).mean()), median_err=float(np.median(err)), within3=float(np.mean(np.abs(err) <= 3)),
                flight_frames_median=float(np.median(fl)), flight_frames_iqr=[float(np.quantile(fl, .25)), float(np.quantile(fl, .75))],
                clip_len_median=float(np.median([r["n"] for r in res])))
    print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, dives=res), open(OUT, "w"))
