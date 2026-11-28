"""Data for experiment figures: anchor screenshot vs our frame; final STL verdicts; rules."""
import json, shutil
import numpy as np, cv2
from common import ROOT
from eval_pdf_anchors import FRAME, V
import s5b_mllm as M
OUT = ROOT / "outputs/figdata2"; OUT.mkdir(exist_ok=True)
A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())["videos"][V]["counts"]; cs = {c["count"]: c for c in A}
bb = M.bbox_fn(V); cap = cv2.VideoCapture(M.VID.format(V)); rows = []
def crop(t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, fr = cap.read()
    x0, y0, x1, y1 = bb(t); cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) * 1.25; w = h * 0.75
    Mx = np.float32([[300 / w, 0, 150 - cx * 300 / w], [0, 400 / h, 200 - cy * 400 / h]])
    return cv2.warpAffine(fr, Mx, (300, 400), flags=cv2.INTER_CUBIC, borderValue=(235, 235, 235))
for im, e, b, mm, ss, ff in FRAME:
    c = cs[f"{e}-{b}"]; gt = mm * 60 + ss + ff / 30
    cv2.imwrite(str(OUT / f"ours_{im:02d}.jpg"), crop(c["beat_time"]))
    cv2.imwrite(str(OUT / f"gtframe_{im:02d}.jpg"), crop(gt))
    shutil.copy(ROOT / f"outputs/s4/imgs/im-{im:03d}.jpg", OUT / f"pdf_{im:02d}.jpg")
    P = cv2.imread(str(ROOT / f"outputs/s4/imgs/im-{im:03d}.jpg")); sc = P.shape[1] / 1280.0
    x0, y0, x1, y1 = bb(gt); cx, cy, h = (x0 + x1) / 2 * sc, (y0 + y1) / 2 * sc, (y1 - y0) * 1.25 * sc; w = h * 0.75
    Mx = np.float32([[300 / w, 0, 150 - cx * 300 / w], [0, 400 / h, 200 - cy * 400 / h]])
    cv2.imwrite(str(OUT / f"pdfcrop_{im:02d}.jpg"), cv2.warpAffine(P, Mx, (300, 400), flags=cv2.INTER_CUBIC, borderValue=(235, 235, 235)))
    rows.append(dict(img=im, count=f"{e}-{b}", gt=gt, beat=c["beat_time"], start=c["start"], end=c["end"]))
json.dump(rows, open(OUT / "anchors.json", "w"))
for f in ("outputs/s5a_stl_cal.json", "rules/rules_v1_cal.json", "outputs/s6_scores.json", "outputs/eval_compiler.json"):
    shutil.copy(ROOT / f, OUT / f.split("/")[-1])
print("ok", len(rows))
