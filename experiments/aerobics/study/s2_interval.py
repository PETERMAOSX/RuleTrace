"""S2b: locate routine start/end on the music timeline, then per video.

Phases per video: pre_video(optional) | preparation | routine | post | (video end)
"""
import json
import numpy as np
from common import ROOT, DUPS, load_audio_align, estimate_beat_grid, limb_energy

N_EIGHT = 28
N_BEATS = N_EIGHT * 8


def main():
    j, al = load_audio_align()
    phase, period = estimate_beat_grid(ROOT / f"outputs/s1/wav/{j['ref']}.wav")
    grid = np.arange(-14.0, 112.0, 0.05)  # reference-time axis
    curves = []
    for v, r in al.items():
        f = ROOT / f"outputs/s2_pose/{v}.npz"
        if v in DUPS or not f.exists():
            continue
        t, e = limb_energy(f)
        tr = t - r["offset_sec"]
        e = e / np.nanpercentile(e, 90)
        ok = ~np.isnan(e)
        c = np.interp(grid, tr[ok], e[ok], left=np.nan, right=np.nan)
        curves.append(c)
    C = np.stack(curves)
    cons = np.nanmedian(C, 0)
    cov = (~np.isnan(C)).sum(0)
    # Routine start = first beat at/after the consensus motion onset.
    # Onset = first time the consensus limb energy stays above ONSET_THR for >= 1 s.
    ONSET_THR = 0.3
    ok = (cov >= 5) & (cons > ONSET_THR)
    win = int(1.0 / 0.05)
    run = np.convolve(ok.astype(int), np.ones(win, int), "valid")
    onset = float(grid[int(np.argmax(run == win))])
    k0 = int(np.ceil((onset - phase) / period))
    s_ref = phase + k0 * period
    e_ref = s_ref + N_BEATS * period
    print(f"consensus motion onset {onset:.2f}s")
    print(f"beat period {period:.4f}s ({60/period:.2f} BPM), phase {phase:.3f}")
    print(f"routine on reference axis: start beat k={k0} t={s_ref:.3f}s, end {e_ref:.3f}s")
    for x in np.arange(np.floor(s_ref) - 4, np.floor(s_ref) + 4, 0.5):
        m = (grid >= x) & (grid < x + 0.5)
        print(f"  start-zone {x:6.1f} cons={np.nanmean(cons[m]):.2f} n={int(np.median(cov[m])) if m.any() else 0}")
    for x in np.arange(np.floor(e_ref) - 4, np.floor(e_ref) + 4, 0.5):
        m = (grid >= x) & (grid < x + 0.5)
        print(f"  end-zone   {x:6.1f} cons={np.nanmean(cons[m]):.2f} n={int(np.median(cov[m])) if m.any() else 0}")
    out = dict(beat_period=period, beat_phase_ref=phase, routine_start_ref=s_ref, routine_end_ref=e_ref,
               n_eight=N_EIGHT, videos={})
    for v, r in al.items():
        off, dur = r["offset_sec"], r["duration"]
        s_v, e_v = s_ref + off, e_ref + off
        out["videos"][v] = dict(
            offset_sec=off, duration=dur,
            routine_start=round(s_v, 3), routine_end=round(e_v, 3),
            start_cut=bool(s_v < 0), end_cut=bool(e_v > dur),
            phases=[p for p in [
                dict(label="preparation", start=0.0, end=round(max(s_v, 0), 3)) if s_v > 0 else None,
                dict(label="routine", start=round(max(s_v, 0), 3), end=round(min(e_v, dur), 3)),
                dict(label="post", start=round(e_v, 3), end=round(dur, 3)) if e_v < dur else None,
            ] if p])
    (ROOT / "outputs/s2_interval.json").write_text(json.dumps(out, indent=1))
    np.save(ROOT / "outputs/s2_consensus.npy", np.stack([grid, cons, cov]))


if __name__ == "__main__":
    main()
