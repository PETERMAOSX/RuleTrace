import sys, glob, numpy as np, cv2
npz, d, out = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(npz); K, S = z["k2d"], z["score"]
fs = sorted(glob.glob(d + "/*.jpg")); idx = np.linspace(0, len(fs) - 1, 8).astype(int)
E = [(5,7),(7,9),(6,8),(8,10),(5,6),(11,12),(5,11),(6,12),(11,13),(13,15),(12,14),(14,16),(15,20),(16,21),(15,24),(16,25),(0,17),(17,18)]
tiles = []
for i in idx:
    im = cv2.imread(fs[i])
    for a, b in E:
        if S[i, a] > .3 and S[i, b] > .3:
            cv2.line(im, tuple(K[i, a].astype(int)), tuple(K[i, b].astype(int)), (0, 255, 0), 1)
    for j in range(26):
        if S[i, j] > .3: cv2.circle(im, tuple(K[i, j].astype(int)), 2, (0, 0, 255), -1)
    cv2.putText(im, f"{i} s={S[i,:17].mean():.2f}", (5, 15), 0, 0.45, (255, 255, 0), 1)
    tiles.append(im)
cv2.imwrite(out, np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
