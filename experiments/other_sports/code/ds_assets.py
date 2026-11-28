"""Example frames with the estimated skeleton for every dataset (run on the compute server).
Usage: python ds_assets.py <out dir>"""
import os, sys, glob, json, re
import numpy as np, cv2
X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds"); OD = sys.argv[1]; os.makedirs(OD, exist_ok=True)
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
ROT = json.load(open(X + "/ego_rotmap.json"))


def frames_of(src):
    p = src.rstrip("/")
    if os.path.isdir(p):
        fs = sorted(glob.glob(p + "/*.jpg"), key=lambda f: int(re.sub(r"\D", "", os.path.basename(f)) or 0))
        return {int(re.sub(r"\D", "", os.path.basename(f)) or 0): f for f in fs}, None
    cap = cv2.VideoCapture(p); return None, cap


def read(src, num, D, cap):
    if D is not None: return cv2.imread(D[num])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(num)); ok, im = cap.read(); return im if ok else None


def draw(im, k, s, lw):
    for a, b in EDGES:
        if s[a] > .3 and s[b] > .3: cv2.line(im, tuple(map(int, k[a])), tuple(map(int, k[b])), (60, 205, 60), lw, cv2.LINE_AA)
    for i in range(17):
        if s[i] > .3: cv2.circle(im, tuple(map(int, k[i])), lw + 1, (60, 205, 60), -1, cv2.LINE_AA)
    return im


def crop(im, k, s, frac):
    h, w = im.shape[:2]; cw = int(w * frac); ch = int(cw * 9 / 16)
    if ch > h: ch = h; cw = int(ch * 16 / 9)
    ok = s[:17] > .3; c = k[:17][ok].mean(0) if ok.sum() >= 3 else np.array([w / 2, h / 2])
    x0 = int(np.clip(c[0] - cw / 2, 0, w - cw)); y0 = int(np.clip(c[1] - ch / 2, 0, h - ch)); return im[y0:y0 + ch, x0:x0 + cw]


def take(tag, src, npz, pos=(0.25, 0.5, 0.75), frac=1.0, stride=None, rot=0, rng=None):
    z = np.load(npz); K, S = z["k2d"], z["score"]; n = len(K); D, cap = frames_of(src)
    if "fnum" in z.files: fn = z["fnum"]
    else:
        N = len(D) if D is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); st = stride or max(1, round(N / n)); fn = np.arange(n) * st
    lo, hi = rng if rng else (0, n)
    out = []
    for j, p in enumerate(pos):
        a, b = int(lo + (hi - lo) * (p - 0.08)), int(lo + (hi - lo) * (p + 0.08)); a, b = max(lo, a), min(hi, max(b, a + 1))
        i = a + int(np.argmax(S[a:b, 5:17].mean(1)))
        num = int(fn[i]) if D is None else min(D, key=lambda q: abs(q - int(fn[i])))
        im = read(src, num, D, cap)
        if im is None: continue
        lw = max(2, int(round(im.shape[0] / 240)))
        im = draw(im, K[i], S[i], lw); im = crop(im, K[i], S[i], frac)
        if rot == 90: im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rot == -90: im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
        cv2.imwrite(f"{OD}/{tag}_{j}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92]); out.append(f"{tag}_{j}.jpg")
    return out


M = {}
fdk = "FINADivingWorldCup2021_Men10m_semifinal_r3__9"; a, b = fdk.split("__")
M["finediving"] = take("finediving", f"{X}/data/finediving/FINADiving_MTL_256s/{a}/{b}", f"{X}/pose_fd_tta/{fdk}.npz", (0.15, 0.45, 0.62))
M["aqa7"] = take("aqa7_dive", f"{X}/data/aqa7/AQA-7/Actions/diving/200.avi", f"{X}/pose_aqa7/diving__200.npz", (0.5,)) + \
            take("aqa7_tramp", f"{X}/data/aqa7/AQA-7/Actions/trampoline/070.avi", f"{X}/pose_aqa7/trampoline__070.npz", (0.4,)) + \
            take("aqa7_fail", f"{X}/data/aqa7/AQA-7/Actions/diving/100.avi", f"{X}/pose_aqa7/diving__100.npz", (0.5,))
M["mtlaqa"] = take("mtlaqa", f"{X}/data/mtlaqa/clips/01/001.mp4", f"{X}/pose_mtlaqa_tta/01__001.npz", (0.15, 0.4, 0.62), frac=0.6)
M["unlv"] = take("unlv", f"{X}/data/unlv/figure_skating/figure_skating_samples/020.avi", f"{X}/pose_skate/figure_skating_samples__020.npz", (0.2, 0.5, 0.8))
M["fisv"] = take("fisv", f"{X}/data/fisv/videos/120.mp4", f"{X}/pose_fisv/videos__120.npz", (0.2, 0.5, 0.8))
QR = json.load(open(X + "/qevd_rotmap.json"))
M["qevd"] = take("qevd", f"{X}/data/qevd/data/0006.mp4", f"{X}/pose_qevd_v2/data__0006.npz", (0.2, 0.5, 0.8), rot=QR.get("data__0006", 0))
ev = json.load(open(X + "/egoexo_dump_mviup_meta.json"))["meta"]
k = next(k for k, v in ev.items() if v["action"] == "Push-ups"); rec = ev[k]["rec"]; st, ed = ev[k]["st_ed"]
M["egoexo"] = []
for view in ("exo_l", "exo_m", "exo_r"):
    z = np.load(f"{X}/pose_egoexo_v2/{rec}__{view}.npz"); fn = z["fnum"]; m = np.where((fn >= st) & (fn <= ed))[0]
    M["egoexo"] += take(f"egoexo_{view}", f"{X}/data/egoexo/frames/{rec}/{view}", f"{X}/pose_egoexo_v2/{rec}__{view}.npz", (0.5,), rot=ROT.get(f"{rec}__{view}", 0), rng=(m[0], m[-1]))
M["rg"] = take("rg_ball", f"{X}/data/rg/videos/Ball_120.mp4", f"{X}/pose_rg/videos__Ball_120.npz", (0.85,), frac=0.7) + \
          take("rg_hoop", f"{X}/data/rg/videos/Hoop_050.mp4", f"{X}/pose_rg/videos__Hoop_050.npz", (0.55,), frac=0.7) + \
          take("rg_clubs", f"{X}/data/rg/videos/Clubs_200.mp4", f"{X}/pose_rg/videos__Clubs_200.npz", (0.62,), frac=0.7)
json.dump(M, open(f"{OD}/ds_meta.json", "w"), indent=1); print({k: len(v) for k, v in M.items()})
