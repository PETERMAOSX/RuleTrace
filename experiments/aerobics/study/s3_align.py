"""S3: music-anchored MAP alignment of each performer to a choreography template.

tau_c = b_{k*+c} + Delta_v + delta_c ; delta by Viterbi with Laplacian smoothness prior
(diagonal-band constrained DTW). Template = label-free DBA-style consensus over all videos
(iteration 0 seeded with the reference video). Counts with large residual cost are flagged
(Drop-DTW-style) as possible missing/incorrect movement.
"""
import argparse, json
import numpy as np
from scipy.stats import spearmanr
from common import ROOT, DUPS, grade
from posefeat import load_signals

SUB = np.array([0.0, 0.25, 0.5, 0.75])  # sub-beat sample positions within one count


def interp_feat(sig, times):
    """Interpolate body-frame bone dirs + mask at arbitrary times -> (n,8,3), (n,8)."""
    t = sig["t"]; Vb, M = sig["Vb"], sig["M"].astype(float)
    idx = np.clip(np.searchsorted(t, times) - 1, 0, len(t) - 2)
    w = np.clip((times - t[idx]) / (t[idx + 1] - t[idx]), 0, 1)[:, None]
    F = Vb[idx] * (1 - w[..., None]) + Vb[idx + 1] * w[..., None]
    F /= np.linalg.norm(F, axis=2, keepdims=True) + 1e-8
    m = np.minimum(M[idx], M[idx + 1]) * ((times >= t[0]) & (times <= t[-1]))[:, None]
    return F, m


def descriptors(sig, starts, period):
    """For each count start time, stack features at sub-beat positions -> (C,4,8,3),(C,4,8)."""
    times = (starts[:, None] + SUB[None] * period).ravel()
    F, m = interp_feat(sig, times)
    C = len(starts)
    return F.reshape(C, len(SUB), 8, 3), m.reshape(C, len(SUB), 8)


def cost(Fd, md, Tf, Tm):
    """Masked mean (1 - cos) between descriptors and template. Returns cost and valid fraction."""
    cos = (Fd * Tf).sum(-1)
    w = md * Tm
    num, den = ((1 - cos) * w).sum((-1, -2)), w.sum((-1, -2))
    return np.where(den > 0, num / np.maximum(den, 1e-8), np.nan), den / w[0].size


def viterbi(Cst, deltas, lam):
    """Cst: (C, D) unary costs (nan -> neutral). Minimise sum unary + lam*|d_c - d_{c-1}|."""
    C, D = Cst.shape
    U = np.where(np.isnan(Cst), np.nanmedian(Cst), Cst)
    pair = lam * np.abs(deltas[:, None] - deltas[None, :])
    acc = U[0].copy(); bp = np.zeros((C, D), int)
    for c in range(1, C):
        tot = acc[:, None] + pair
        bp[c] = tot.argmin(0); acc = tot.min(0) + U[c]
    path = np.zeros(C, int); path[-1] = int(acc.argmin())
    for c in range(C - 1, 0, -1):
        path[c - 1] = bp[c, path[c]]
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_lag", type=float, default=0.8)
    ap.add_argument("--lam", type=float, default=0.25, help="smoothness weight per second of lag change")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--ref", default="R03")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    I = json.loads((ROOT / "outputs/s2_interval.json").read_text())
    T, nC = I["beat_period"], I["n_eight"] * 8
    vids = [v for v in I["videos"] if v not in DUPS and (ROOT / f"outputs/s2_pose/{v}.npz").exists()]
    sig = {v: load_signals(ROOT / f"outputs/s2_pose/{v}.npz") for v in vids}
    # count c is centred on its beat b_c: interval [b_c - T/2, b_c + T/2) (validated on PDF anchors)
    music = {v: I["videos"][v]["routine_start"] + np.arange(nC) * T - T / 2 for v in vids}
    step = 1 / 15
    deltas = np.arange(-a.max_lag, a.max_lag + 1e-9, step)

    # iteration 0 template: reference video on its music grid
    Tf, Tm = descriptors(sig[a.ref], music[a.ref], T)
    res = {}
    for it in range(a.iters + 1):
        res = {}
        for v in vids:
            Cst = np.zeros((nC, len(deltas))); Vf = np.zeros_like(Cst)
            for j, d in enumerate(deltas):
                Fd, md = descriptors(sig[v], music[v] + d, T)
                Cst[:, j], Vf[:, j] = cost(Fd, md, Tf, Tm)
            path = viterbi(Cst, deltas, a.lam / step)
            dsel = deltas[path]
            Fd, md = descriptors(sig[v], music[v] + dsel, T)
            cs, vf = cost(Fd, md, Tf, Tm)
            c0, _ = cost(*descriptors(sig[v], music[v], T), Tf, Tm)
            res[v] = dict(delta=dsel, cost=cs, cost_grid=c0, valid=vf, F=Fd, m=md)
        if it == a.iters:
            break
        # DBA-style update: masked mean of aligned descriptors over all videos, renormalised
        Fs = np.stack([res[v]["F"] * res[v]["m"][..., None] for v in vids]).sum(0)
        Ms = np.stack([res[v]["m"] for v in vids]).sum(0)
        Tf = Fs / (np.linalg.norm(Fs, axis=-1, keepdims=True) + 1e-8)
        Tm = (Ms >= 3).astype(float)
        print(f"iter {it}: mean aligned cost {np.nanmean([np.nanmean(res[v]['cost']) for v in vids]):.4f}")

    # flags: robust z-score of per-count cost across videos (Drop-DTW-style outlier)
    allc = np.stack([res[v]["cost"] for v in vids])
    med = np.nanmedian(allc, 0); mad = np.nanmedian(np.abs(allc - med), 0) * 1.4826 + 1e-3
    out = dict(beat_period=T, n_counts=nC, lam=a.lam, max_lag=a.max_lag, template="DBA-consensus", videos={})
    summary = []
    for v in vids:
        r = res[v]; z = (r["cost"] - med) / mad
        tau = music[v] + r["delta"]
        dur = I["videos"][v]["duration"]
        counts = []
        for c in range(nC):
            e8, b = c // 8 + 1, c % 8 + 1
            st, en = tau[c], (tau[c + 1] if c + 1 < nC else tau[c] + T)
            status = "out_of_video" if (st < 0 or en > dur) else ("low_visibility" if r["valid"][c] < 0.5 else
                      ("mismatch" if z[c] > 3.5 else "ok"))
            counts.append(dict(count=f"{e8}-{b}", eight=e8, beat=b, start=round(float(st), 3), end=round(float(en), 3), beat_time=round(float(st + T / 2), 3),
                               delta=round(float(r["delta"][c]), 3), cost=None if np.isnan(r["cost"][c]) else round(float(r["cost"][c]), 4),
                               z=None if np.isnan(z[c]) else round(float(z[c]), 2), status=status))
        out["videos"][v] = dict(zscale=sig[v]["zscale"], bone_cv=round(sig[v]["bone_cv"], 4), counts=counts)
        teacher = grade(v)
        summary.append((v, teacher, float(np.nanmean(r["cost"])), float(np.nanmean(r["cost_grid"])),
                        float(np.mean(np.abs(r["delta"]))), sum(c["status"] == "mismatch" for c in counts)))
    (ROOT / f"outputs/s3_alignment{a.tag}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ROOT / f"outputs/s3_template{a.tag}.npz", Tf=Tf, Tm=Tm)
    print(f"{'video':12s} teacher  cost_aligned  cost_grid  |lag|s  mismatches")
    for s in sorted(summary, key=lambda x: -x[1]):
        print(f"{s[0]:12s} {s[1]:5d}   {s[2]:.4f}       {s[3]:.4f}    {s[4]:.3f}   {s[5]}")
    tch = [s[1] for s in summary]
    for name, k in [("aligned cost", 2), ("grid cost (no DTW)", 3), ("|lag|", 4), ("mismatches", 5)]:
        r, p = spearmanr(tch, [-s[k] for s in summary])
        print(f"SRCC(teacher, -{name}) = {r:.3f} (p={p:.3g})")


if __name__ == "__main__":
    main()
