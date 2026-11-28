"""Diving rules on MTL-AQA dives at full 1280x720 (vs AQA-7 diving at 320x240 / FineDiving at 455x256).
Phases from the FineDiving phase-proportion template and position inferred from pose, exactly as for AQA-7 diving.
Label: execution = final_score / difficulty (sum of the three counted awards), and final_score.
Usage: FD_ROOT=... python mtlaqa_eval.py <mtlaqa_ann.json> <pose dir> <out.json>"""
import json, os, sys, glob
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dive_eval as E
from phase_detect import detect_entry, splash_curve_frames
import cv2
POS_SRC = os.environ.get("POS_SRC", "pose")      # pose: inferred as for AQA-7; label: MTL-AQA position code (1 pike, 2 tuck, 0 free)
PHASE = os.environ.get("PHASE", "template")     # template: FineDiving proportions; splash: entry from the splash onset (+6 fr, tuned on FineDiving train)
CLIPS = os.environ.get("CLIPS", os.path.join(os.environ.get("AQA_DATA", "data"), "aqa_xds/data/mtlaqa/clips"))
FLIGHT = 37                                      # median FineDiving flight length in frames (takeoff end -> entry), 25 fps
AF, PD, OUT = sys.argv[1:4]; A = json.load(open(AF))
DIVE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_diving_v1.json")))["rules"]


def fd_template():
    te, es = [], []
    for k, v in E.FINE.items():
        if "ynchron" in k[0]: continue
        lab = v["frames_labels"]; n = len(lab); t = np.where(lab <= 7)[0]; e = np.where(lab == 36)[0]
        if len(t) and len(e): te.append((t[-1] + 1) / n); es.append(e[0] / n)
    return float(np.median(te)), float(np.median(es))


def infer_position(sg, m):
    h, _ = sg.get("hip_min"); k, _ = sg.get("knee_min"); h, k = h[m], k[m]
    if np.isnan(h).all(): return "unknown"
    hp, kp = np.nanpercentile(h, 20), np.nanpercentile(k, 20) if not np.isnan(k).all() else 180
    return "tuck" if hp <= 135 and kp <= 135 else ("pike" if hp <= 135 else "straight")


def win(n, a, b):
    m = np.zeros(n, bool); m[int(a * n):max(int(b * n), int(a * n) + 1)] = True; return m


def eval_rules(sg, S, rules, wins):
    out = []
    for r in rules:
        m = wins.get(r["phase"])
        if m is None or not m.any():
            out.append(dict(rule_id=r["rule_id"], verdict="?", rho=None, why="no_window")); continue
        if np.median(S[m][:, [5, 6, 11, 12]].min(1)) < E.VIS:
            out.append(dict(rule_id=r["rule_id"], verdict="?", rho=None, why="low_visibility")); continue
        e, _ = E.evaluate_rule(sg, r, m); e["rule_id"] = r["rule_id"]; out.append(e)
    return out


T_END, E_START = fd_template(); res = {}
for f in sorted(glob.glob(f"{PD}/*.npz")):
    key = os.path.basename(f)[:-4]
    if key not in A: continue
    a = A[key]; z = np.load(f); K, S = z["k2d"].astype(float), z["score"].astype(float); S = E.reject_outliers(K, S); n = len(K)
    sg = E.Sig(K, S, np.zeros(n)); pos = infer_position(sg, win(n, T_END + 0.1, E_START - 0.05)) if POS_SRC == "pose" else {1: "pike", 2: "tuck"}.get(a["position"], "free")
    if PHASE == "splash":
        cap = cv2.VideoCapture(f"{CLIPS}/{key[:2]}/{key[4:]}.mp4"); frs = []
        while True:
            ok, im = cap.read()
            if not ok: break
            frs.append(cv2.resize(im, (455, 256)))
        c = splash_curve_frames(frs[:n]); d, amp = detect_entry(c) if len(c) > 10 else (int(E_START * n), 0)
        ent = d + 6 if amp > 0.02 else int(E_START * n); te = max(1, ent - FLIGHT)
        mk = lambda a, b: (lambda m: (m.__setitem__(slice(max(0, a), max(min(b, n), max(0, a) + 1)), True), m)[1])(np.zeros(n, bool))
        fl = mk(te, ent); W = dict(takeoff=mk(0, te), flight=fl, pre_entry=mk(ent - 3, ent + 4), flight_pos=mk(te + 4, ent - 4))
    else:
        fl = win(n, T_END, E_START)
        W = dict(takeoff=win(n, 0, T_END), flight=fl, pre_entry=win(n, E_START - 0.03, E_START + 0.12), flight_pos=fl)
    rules = [r for r in DIVE if r["rule_id"] not in ("D10", "D11", "D12") and (not r["when"].startswith("pos=") or r["when"][4:] == pos)]
    rr = eval_rules(sg, S, rules, W)
    res[key] = dict(final=a["final_score"], dd=a["difficulty"], exe=a["final_score"] / a["difficulty"], pos=pos, pos_code=a["position"], test=a["test"], rules=rr,
                    pose_conf=float(np.mean(S[:, :17])), wh=z["wh"].tolist() if "wh" in z.files else None)
json.dump(res, open(OUT, "w"), indent=0)
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))
ks = sorted(res); comp = np.array([np.mean([sig(r["rho"] / .5) for r in res[k]["rules"] if r["rho"] is not None] or [np.nan]) for k in ks]); ok = ~np.isnan(comp)
exe = np.array([res[k]["exe"] for k in ks]); fin = np.array([res[k]["final"] for k in ks]); te = np.array([res[k]["test"] for k in ks])
rng = np.random.default_rng(0)
def ci(x, y):
    b = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(1000))]; return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]
summ = dict(pos_src=POS_SRC, phase=PHASE, n=len(ks), coverage=float(np.mean([r["rho"] is not None for k in ks for r in res[k]["rules"]])),
            rho_exe=float(spearmanr(comp[ok], exe[ok])[0]), rho_exe_ci=ci(comp[ok], exe[ok]), rho_final=float(spearmanr(comp[ok], fin[ok])[0]),
            rho_exe_test=float(spearmanr(comp[ok & te], exe[ok & te])[0]), n_test=int((ok & te).sum()))
for rid in sorted({r["rule_id"] for k in ks for r in res[k]["rules"]}):
    v = np.array([next((r["rho"] for r in res[k]["rules"] if r["rule_id"] == rid and r["rho"] is not None), np.nan) for k in ks]); m = ~np.isnan(v)
    summ[rid] = dict(coverage=float(m.mean()), pass_rate=float(np.mean(v[m] > 0)) if m.any() else None, rho_exe=float(spearmanr(v[m], exe[m])[0]) if m.sum() > 10 else None)
print(json.dumps(summ, indent=1)); json.dump(summ, open(OUT.replace(".json", "_summary.json"), "w"), indent=1)
