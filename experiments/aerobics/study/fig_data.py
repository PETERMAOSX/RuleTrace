"""Dump real intermediate data for the method / teaser figures -> outputs/figdata/"""
import json, os
os.environ["AQA_GATE"] = "1"
import numpy as np, cv2, librosa
from common import ROOT, DUPS, load_audio_align, limb_energy, grade
from posefeat import load_signals
import s3_align as S3
import s5_stl as S5
import s5b_mllm as M

OUT = ROOT / "outputs/figdata"; OUT.mkdir(parents=True, exist_ok=True)
I = json.loads((ROOT / "outputs/s2_interval.json").read_text())
A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())["videos"]
T = I["beat_period"]; j, al = load_audio_align()
STU, EX, TEASE = "R16", "R05", "R02"
D = {}

# 1. audio: onset envelope + long-lag autocorrelation (reference)
sr, hop = 22050, 128
y, _ = librosa.load(ROOT / f"outputs/s1/wav/{j['ref']}.wav", sr=sr)
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
ac = librosa.autocorrelate(env - env.mean()); lags = np.arange(len(ac)) * hop / sr
D["env_t"] = np.arange(len(env)) * hop / sr; D["env"] = env
m = lags < 16; D["ac_lag"] = lags[m]; D["ac"] = ac[m] / ac[0]
D["beat_phase"] = I["beat_phase_ref"]; D["T"] = T
D["rs_ref"] = I["routine_start_ref"]; D["re_ref"] = I["routine_end_ref"]
# student audio envelope on its own axis (for sync illustration)
y2, _ = librosa.load(ROOT / f"outputs/s1/wav/{TEASE}.wav", sr=sr)
e2 = librosa.onset.onset_strength(y=y2, sr=sr, hop_length=hop)
D["env2_t"] = np.arange(len(e2)) * hop / sr; D["env2"] = e2; D["off2"] = al[TEASE]["offset_sec"]

# 2. consensus motion energy + individual curves
cons = np.load(ROOT / "outputs/s2_consensus.npy"); D["cons_grid"], D["cons"], D["cons_cov"] = cons
ind = []
for v in sorted(al):
    f = ROOT / f"outputs/s2_pose/{v}.npz"
    if v in DUPS or not f.exists(): continue
    t, e = limb_energy(f); tr = t - al[v]["offset_sec"]; e = e / np.nanpercentile(e, 90); ok = ~np.isnan(e)
    ind.append(np.interp(cons[0], tr[ok], e[ok], left=np.nan, right=np.nan))
D["ind"] = np.stack(ind)
# teaser video full-length energy on its own axis
t, e = limb_energy(ROOT / f"outputs/s2_pose/{TEASE}.npz"); D["tease_t"], D["tease_e"] = t, e / np.nanpercentile(e, 90)
D["tease_rs"], D["tease_re"], D["tease_dur"] = I["videos"][TEASE]["routine_start"], I["videos"][TEASE]["routine_end"], I["videos"][TEASE]["duration"]

# 3. alignment lattice for the student with the final template
tpl = np.load(ROOT / "outputs/s3_template.npz"); Tf, Tm = tpl["Tf"], tpl["Tm"]
sig = load_signals(ROOT / f"outputs/s2_pose/{STU}.npz")
nC = 224; music = I["videos"][STU]["routine_start"] + np.arange(nC) * T - T / 2
step = 1 / 15; deltas = np.arange(-0.8, 0.8 + 1e-9, step)
Cst = np.zeros((nC, len(deltas)))
for k, d in enumerate(deltas):
    Cst[:, k], _ = S3.cost(*S3.descriptors(sig, music + d, T), Tf, Tm)
path = S3.viterbi(Cst, deltas, 0.25 / step)
D["lat_cost"], D["lat_deltas"], D["lat_path"] = Cst, deltas, deltas[path]
D["lags_all"] = np.array([[c["delta"] for c in A[v]["counts"]] for v in sorted(A)])
D["lags_names"] = np.array(sorted(A)); D["lags_teacher"] = np.array([grade(v) for v in sorted(A)])

# 4. STL example: rule R06 at 3-5 (left arm up 45 deg AND right hand on hip), student vs exemplar
R = json.loads((ROOT / "rules/rules_v1_cal.json").read_text())["instances"]
rule = [x for x in R if x["rule_id"] == "R06" and x["count"] == "3-5"][0]
D["rule_json"] = json.dumps(rule, ensure_ascii=False)
for tag, v in (("stu", STU), ("ex", EX)):
    sg = S5.Signals(load_signals(ROOT / f"outputs/s2_pose/{v}.npz"), np.load(ROOT / f"outputs/s2_pose/{v}.npz")["k2d"].astype(float))
    c = {x["count"]: x for x in A[v]["counts"]}["3-5"]
    bt = c["beat_time"]; m = (sg.t >= bt - 1.5 * T) & (sg.t < bt + 1.5 * T)
    D[f"{tag}_t"] = sg.t[m] - bt
    for i, p in enumerate(rule["predicates"]):
        r, ok, x = S5.atom_rho(sg, p, m); D[f"{tag}_x{i}"] = x; D[f"{tag}_r{i}"] = np.where(ok, r, np.nan)
    D[f"{tag}_facing"] = sg.facing[m]
    D[f"{tag}_verdict"] = json.dumps(S5.evaluate(sg, [rule], A[v]["counts"])[0])
    # gating trace over the whole routine
    D[f"{tag}_facing_all"] = sg.facing; D[f"{tag}_t_all"] = sg.t
    D[f"{tag}_rs"] = I["videos"][v]["routine_start"]
np.savez_compressed(OUT / "figdata.npz", **D)

# 5. frames
def grab(v, t):
    cap = cv2.VideoCapture(M.VID.format(v)); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, fr = cap.read(); return fr
dur = I["videos"][TEASE]["duration"]; rs, re_ = I["videos"][TEASE]["routine_start"], I["videos"][TEASE]["routine_end"]
for name, t in (("prep", rs * 0.5), ("start", rs + 0.3), ("mid1", rs + 20), ("mid2", rs + 55), ("end", re_ - 1.0), ("post", min(dur - 0.3, re_ + 2))):
    cv2.imwrite(str(OUT / f"tease_{name}.jpg"), grab(TEASE, t), [cv2.IMWRITE_JPEG_QUALITY, 88])
json.dump(dict(prep=rs * 0.5, start=rs + 0.3, mid1=rs + 20, mid2=rs + 55, end=re_ - 1.0, post=min(dur - 0.3, re_ + 2)), open(OUT / "tease_times.json", "w"))
cache = {v: (cv2.VideoCapture(M.VID.format(v)), M.bbox_fn(v)) for v in (STU, EX)}
beats = [f"3-{b}" for b in range(1, 9)]
cv2.imwrite(str(OUT / "strip_stu_e3.jpg"), M.strip(STU, A[STU]["counts"], beats, cache))
cv2.imwrite(str(OUT / "strip_ex_e3.jpg"), M.strip(EX, A[EX]["counts"], beats, cache))
# single frames + 2D keypoints at 3-5 for predicate illustration
for tag, v in (("stu", STU), ("ex", EX)):
    c = {x["count"]: x for x in A[v]["counts"]}["3-5"]; d = np.load(ROOT / f"outputs/s2_pose/{v}.npz")
    k = int(np.argmin(np.abs(d["t"] - c["beat_time"])))
    cv2.imwrite(str(OUT / f"kp_{tag}.jpg"), grab(v, float(d["t"][k])), [cv2.IMWRITE_JPEG_QUALITY, 90])
    np.save(OUT / f"kp_{tag}.npy", np.concatenate([d["k2d"][k][:, :2], d["score"][k][:, None]], 1))
print("ok", list(D)[:8], len(D))
