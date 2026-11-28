import sys, numpy as np
d = np.load(f"outputs/s2_pose/{sys.argv[1]}.npz")
t, k, s, v = d["t"], d["k2d"][:, :17], d["score"][:, :17], d["valid"]
sh = (k[:, 5] + k[:, 6]) / 2; hp = (k[:, 11] + k[:, 12]) / 2
torso = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
kn = (k - hp[:, None]) / torso  # body-centred, scale-normalised
vel = np.linalg.norm(np.diff(kn, axis=0), axis=2) * (1 / np.diff(t)[:, None])
vel[(s[1:] < 0.3) | (s[:-1] < 0.3)] = np.nan
e = np.nanmean(vel[:, [7, 8, 9, 10, 13, 14, 15, 16]], axis=1)
travel = np.linalg.norm(np.diff(hp, axis=0), axis=1) / torso / np.diff(t)
print("valid frac", v.mean().round(3), "torso px", round(float(torso), 1))
for sec in range(0, int(t[-1]) + 1):
    m = (t[1:] >= sec) & (t[1:] < sec + 1)
    print(f"{sec:4d} limb={np.nanmean(e[m]):5.2f} travel={np.nanmean(travel[m]):5.2f} " + "#" * int(min(np.nanmean(e[m]) * 4, 60)))
