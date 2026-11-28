"""Collect qualitative assets for the cross-dataset figures (run on the compute server).
Writes crops (jpg) and small json with curves into <out dir>."""
import json, os, sys, glob
import numpy as np, cv2
X = os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds"); OD = sys.argv[1]; os.makedirs(OD, exist_ok=True)
sys.path.insert(0, X + "/code"); os.environ.setdefault("FD_ROOT", X + "/data/finediving/")
import dive_eval as E
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
FD = X + "/data/finediving/FINADiving_MTL_256s"


def draw(im, k, s, col, thr=0.3, lw=2):
    im = im.copy()
    for i, j in EDGES:
        if s[i] > thr and s[j] > thr: cv2.line(im, tuple(map(int, k[i])), tuple(map(int, k[j])), col, lw, cv2.LINE_AA)
    for i in range(17):
        if s[i] > thr: cv2.circle(im, tuple(map(int, k[i])), lw + 1, col, -1, cv2.LINE_AA)
    return im


def crop(im, k, s, size, thr=0.3, fallback=None):
    ok = s[:17] > thr
    c = k[:17][ok].mean(0) if ok.sum() >= 3 else (fallback if fallback is not None else np.array(im.shape[1::-1]) / 2)
    h, w = im.shape[:2]; x0 = int(np.clip(c[0] - size / 2, 0, max(0, w - size))); y0 = int(np.clip(c[1] - size / 2, 0, max(0, h - size)))
    return im[y0:y0 + size, x0:x0 + size], c


def fd_frames(key):
    a, b = key.split("__"); fs = sorted(glob.glob(f"{FD}/{a}/{b}/*.jpg"), key=lambda f: int("".join(ch for ch in os.path.basename(f) if ch.isdigit()) or 0)); return fs


meta = {}
# (a) rotation test: FineDiving test dives; flight frames where the rotated pose was kept and body confidence rose most
cands = []
for f in sorted(glob.glob(X + "/pose_fd_tta/*.npz")):
    key = os.path.basename(f)[:-4]; b = np.load(f); a = np.load(X + "/pose_fd/" + key + ".npz")
    n = min(len(a["score"]), len(b["score"])); fine = E.FINE.get(tuple([key.split("__")[0], int(key.split("__")[1])]))
    if fine is None: continue
    lab = fine["frames_labels"][:n]; fl = np.array([int(x) > 7 and int(x) not in (36, 38) for x in lab])
    d = b["score"][:n, 5:17].mean(1) - a["score"][:n, 5:17].mean(1); d = np.where(fl & (b["track"][:n] >= 10), d, -1)
    i = int(np.argmax(d)); cands.append((d[i], key, i))
    post = np.where(np.array([int(x) == 36 for x in lab]))[0]
    if len(post):
        j = int(post[-1]); cands.append((-10 - (b["score"][j, 5:17].mean() - a["score"][j, 5:17].mean()), key, j))   # failure candidates: after entry
cands.sort(reverse=True); good = [c for c in cands if c[0] > 0][:6]
fails = sorted([c for c in cands if c[0] <= -10])[:3]
rot = []
for tag, lst in (("good", good), ("fail", fails)):
    for v, key, i in lst:
        fs = fd_frames(key)
        if i >= len(fs): continue
        im = cv2.imread(fs[i]); im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        a = np.load(X + "/pose_fd/" + key + ".npz"); b = np.load(X + "/pose_fd_tta/" + key + ".npz")
        ka, sa, kb, sb = a["k2d"][i] * 2, a["score"][i], b["k2d"][i] * 2, b["score"][i]
        ca, c = crop(draw(im, ka, sa, (60, 60, 230)), kb, sb, 300)
        cb, _ = crop(draw(im, kb, sb, (80, 190, 40)), kb, sb, 300)
        nm = f"rot_{tag}_{key}_{i}"; cv2.imwrite(f"{OD}/{nm}_base.jpg", ca); cv2.imwrite(f"{OD}/{nm}_tta.jpg", cb)
        rot.append(dict(name=nm, tag=tag, key=key, frame=int(i), conf_base=float(sa[5:17].mean()), conf_tta=float(sb[5:17].mean()), rot=int(b["track"][i]) // 10 * 90))
meta["rotation"] = rot
# (b) splash-based entry detection on a FineDiving training dive (median-error case)
from phase_detect import detect_entry
V = json.load(open(X + "/phase_val_train.json"))["dives"]
good = sorted([r for r in V if abs(r["det"] + 6 - r["entry"]) <= 2], key=lambda r: -r["amp"])
def clean(r):
    a, b = r["key"].split("__"); c = E.splash_curve(f"{FD}/{a}/{b}", r["n"]); pk = int(np.argmax(c)); d = r["det"] + 6
    return pk >= d + 2 and c[:max(1, d - 6)].max() < 0.3 * c[pk]
r = next(r for r in good[:60] if clean(r)); key = r["key"]; fs = fd_frames(key); n = r["n"]
curve = E.splash_curve(f"{FD}/{key.split('__')[0]}/{key.split('__')[1]}", n).tolist()
d, amp = detect_entry(np.array(curve)); ent = d + 6
for nm, i in (("splash_pre", ent - 8), ("splash_det", ent), ("splash_post", min(n - 1, ent + 10))):
    cv2.imwrite(f"{OD}/{nm}.jpg", cv2.imread(fs[i]))
meta["splash"] = dict(key=key, curve=curve, det=int(ent), entry=int(r["entry"]), takeoff_end=int(r["takeoff_end"]), frames=[ent - 8, ent, min(n - 1, ent + 10)])
# (c) EgoExo: one sit-up instance, three exocentric views; side cameras shown upright; old (sideways) vs new (upright) pose
M = json.load(open(X + "/egoexo_dump_mviup_meta.json"))["meta"]; ROT = json.load(open(X + "/ego_rotmap.json"))
k = next(k for k, v in M.items() if v["action"] == "Sit-ups" and len(v["views"]) == 3 and f"{v['rec']}__exo_l" in ROT and f"{v['rec']}__exo_r" in ROT)
rec = M[k]["rec"]; st, ed = M[k]["st_ed"]; views = []
zl = np.load(f"{X}/pose_egoexo_v2/{rec}__exo_l.npz"); fl = zl["fnum"]; t = int(fl[(fl >= st) & (fl <= ed)][len(fl[(fl >= st) & (fl <= ed)]) // 3])
for view in ("exo_l", "exo_m", "exo_r"):
    im = cv2.imread(f"{X}/data/egoexo/frames/{rec}/{view}/frame_{t:010d}.jpg")
    if im is None: continue
    r = ROT.get(f"{rec}__{view}", 0); up = lambda x: cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE) if r == 90 else (cv2.rotate(x, cv2.ROTATE_90_CLOCKWISE) if r == -90 else x)
    for tag, d in (("old", "pose_egoexo"), ("new", "pose_egoexo_v2")):
        z = np.load(f"{X}/{d}/{rec}__{view}.npz"); fn = z["fnum"]; ii = int(np.argmin(abs(fn - t)))
        cv2.imwrite(f"{OD}/ego_{view}_{tag}.jpg", up(draw(im, z["k2d"][ii], z["score"][ii], (80, 190, 40) if tag == "new" else (60, 60, 230), lw=3)))
        views.append(dict(view=view, tag=tag, rot=r, frame=t, conf=float(z["score"][ii, 5:17].mean())))
meta["egoexo"] = dict(key=k, action="Sit-ups", views=views)
json.dump(meta, open(f"{OD}/qual_meta.json", "w"), indent=1)
print(json.dumps({kk: (len(v) if isinstance(v, list) else "ok") for kk, v in meta.items()}))
