"""Temporal grounding: music grid + per-count lag by Viterbi (diagonal-band DTW) against a choreography template.

tau_c = b_{k*+c} + Delta_v + delta_c, where b is the music beat grid, Delta_v the recording's audio offset and
delta_c the performer's own lead/lag, estimated by MAP with a Laplacian smoothness prior.
"""
from __future__ import annotations

import numpy as np

SUB = np.array([0.0, 0.25, 0.5, 0.75])  # sub-beat sample positions inside one count


def interp_feat(sig, times):
    """Body-frame bone directions + mask interpolated at arbitrary times -> (n,8,3), (n,8)."""
    t = sig["t"]; Vb, M = sig["Vb"], sig["M"].astype(float)
    idx = np.clip(np.searchsorted(t, times) - 1, 0, len(t) - 2)
    w = np.clip((times - t[idx]) / (t[idx + 1] - t[idx]), 0, 1)[:, None]
    F = Vb[idx] * (1 - w[..., None]) + Vb[idx + 1] * w[..., None]
    F /= np.linalg.norm(F, axis=2, keepdims=True) + 1e-8
    m = np.minimum(M[idx], M[idx + 1]) * ((times >= t[0]) & (times <= t[-1]))[:, None]
    return F, m


def descriptors(sig, starts, period):
    """Per count start time, features at the sub-beat positions -> (C,4,8,3), (C,4,8)."""
    starts = np.asarray(starts, float)
    times = (starts[:, None] + SUB[None] * period).ravel()
    F, m = interp_feat(sig, times)
    C = len(starts)
    return F.reshape(C, len(SUB), 8, 3), m.reshape(C, len(SUB), 8)


def cost(Fd, md, Tf, Tm):
    """Masked mean (1 - cos) between descriptors and template, and the valid fraction per count."""
    cos = (Fd * Tf).sum(-1)
    w = md * Tm
    num, den = ((1 - cos) * w).sum((-1, -2)), w.sum((-1, -2))
    return np.where(den > 0, num / np.maximum(den, 1e-8), np.nan), den / w[0].size


def viterbi(Cst, deltas, lam):
    """Minimise sum_c Cst[c, d_c] + lam * |delta_{d_c} - delta_{d_{c-1}}| exactly (NaN costs -> neutral)."""
    C, D = Cst.shape
    U = np.where(np.isnan(Cst), np.nanmedian(Cst) if np.isfinite(Cst).any() else 0.0, Cst)
    pair = lam * np.abs(deltas[:, None] - deltas[None, :])
    acc = U[0].copy(); bp = np.zeros((C, D), int)
    for c in range(1, C):
        tot = acc[:, None] + pair
        bp[c] = tot.argmin(0); acc = tot.min(0) + U[c]
    path = np.zeros(C, int); path[-1] = int(acc.argmin())
    for c in range(C - 1, 0, -1):
        path[c - 1] = bp[c, path[c]]
    return path


def count_name(c: int, per: int = 8) -> str:
    return f"{c // per + 1}-{c % per + 1}"


def align_routine(sig, routine_start, period, n_counts, Tf, Tm, duration, max_lag=0.8, lam=0.25, step=1 / 15, per=8):
    """Align one recording. `routine_start` is the music time of the first count *in this recording's clock*.

    Count c is centred on its beat: [b_c - T/2, b_c + T/2) shifted by the estimated lag.
    Returns dict(T, routine_start, routine_end, counts=[...]).
    """
    music = routine_start + np.arange(n_counts) * period - period / 2
    deltas = np.arange(-max_lag, max_lag + 1e-9, step)
    Cst = np.zeros((n_counts, len(deltas)))
    for j, d in enumerate(deltas):
        Cst[:, j], _ = cost(*descriptors(sig, music + d, period), Tf, Tm)
    path = viterbi(Cst, deltas, lam / step); dsel = deltas[path]
    cs, vf = cost(*descriptors(sig, music + dsel, period), Tf, Tm)
    tau = music + dsel
    counts = []
    for c in range(n_counts):
        st, en = tau[c], (tau[c + 1] if c + 1 < n_counts else tau[c] + period)
        status = "out_of_video" if (st < 0 or en > duration) else ("low_visibility" if vf[c] < 0.5 else "ok")
        counts.append(dict(count=count_name(c, per), eight=c // per + 1, beat=c % per + 1, start=float(st), end=float(en),
                           beat_time=float(st + period / 2), delta=float(dsel[c]),
                           cost=None if np.isnan(cs[c]) else float(cs[c]), status=status))
    return dict(T=float(period), routine_start=float(routine_start), routine_end=float(routine_start + n_counts * period),
                counts=counts)


def build_template(sigs: dict, music_starts: dict, period, n_counts, seed_key, iters=2, max_lag=0.8, lam=0.25,
                   step=1 / 15, min_support=3):
    """Label-free DBA-style consensus template over several recordings (iteration 0 = `seed_key` on its music grid).

    sigs: name -> signals; music_starts: name -> routine start in that recording's clock.
    Returns (Tf, Tm, per-recording deltas).
    """
    music = {v: music_starts[v] + np.arange(n_counts) * period - period / 2 for v in sigs}
    deltas = np.arange(-max_lag, max_lag + 1e-9, step)
    Tf, Tm = descriptors(sigs[seed_key], music[seed_key], period)
    res = {}
    for it in range(iters + 1):
        res = {}
        for v, sg in sigs.items():
            Cst = np.zeros((n_counts, len(deltas)))
            for j, d in enumerate(deltas):
                Cst[:, j], _ = cost(*descriptors(sg, music[v] + d, period), Tf, Tm)
            dsel = deltas[viterbi(Cst, deltas, lam / step)]
            Fd, md = descriptors(sg, music[v] + dsel, period)
            res[v] = dict(delta=dsel, F=Fd, m=md)
        if it == iters:
            break
        Fs = np.stack([r["F"] * r["m"][..., None] for r in res.values()]).sum(0)
        Ms = np.stack([r["m"] for r in res.values()]).sum(0)
        Tf = Fs / (np.linalg.norm(Fs, axis=-1, keepdims=True) + 1e-8)
        Tm = (Ms >= min(min_support, len(sigs))).astype(float)
    return Tf, Tm, {v: r["delta"] for v, r in res.items()}


def limb_energy(t, k2d, score):
    """Torso-normalised limb speed (used to find where the routine starts on the music axis)."""
    k, s = np.asarray(k2d)[:, :17], np.asarray(score)[:, :17]
    hp = (k[:, 11] + k[:, 12]) / 2; sh = (k[:, 5] + k[:, 6]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
    kn = (k - hp[:, None]) / torso
    vel = np.linalg.norm(np.diff(kn, axis=0), axis=2) / np.diff(t)[:, None]
    vel[(s[1:] < 0.3) | (s[:-1] < 0.3)] = np.nan
    return np.asarray(t)[1:], np.nanmean(vel[:, [7, 8, 9, 10, 13, 14, 15, 16]], axis=1)


def locate_routine(energy_curves, phase, period, n_counts, onset_thr=0.3, min_support=5, hold=1.0, grid_step=0.05,
                   span=(-14.0, 200.0)):
    """Routine start on the reference music axis = first beat at/after the consensus motion onset.

    energy_curves: list of (t_ref, energy) already shifted to the reference clock.
    """
    grid = np.arange(span[0], span[1], grid_step)
    C = []
    for t, e in energy_curves:
        e = e / np.nanpercentile(e, 90); ok = ~np.isnan(e)
        C.append(np.interp(grid, t[ok], e[ok], left=np.nan, right=np.nan))
    C = np.stack(C); cons = np.nanmedian(C, 0); cov = (~np.isnan(C)).sum(0)
    ok = (cov >= min(min_support, len(energy_curves))) & (cons > onset_thr)
    win = int(round(hold / grid_step))
    run = np.convolve(ok.astype(int), np.ones(win, int), "valid")
    if not (run == win).any():
        raise ValueError("no sustained motion onset found")
    onset = float(grid[int(np.argmax(run == win))])
    k0 = int(np.ceil((onset - phase) / period))
    start = phase + k0 * period
    return dict(onset=onset, start_beat=k0, routine_start_ref=float(start), routine_end_ref=float(start + n_counts * period))
