"""Draw RTMW 2D skeleton (COCO-17 + score) at the beat frame for given (video, count) items."""
import os
import sys, json, cv2, numpy as np
sys.path.insert(0, "src")
from common import ROOT
A = json.load(open("outputs/s3_alignment.json"))["videos"]
ED = [(5,7),(7,9),(6,8),(8,10),(5,6),(11,12),(5,11),(6,12),(11,13),(13,15),(12,14),(14,16),(0,5),(0,6)]
tiles = []
for item in sys.argv[2:]:
    v, cnt = item.split(":")
    c = {x["count"]: x for x in A[v]["counts"]}[cnt]
    d = np.load(f"outputs/s2_pose/{v}.npz"); i = int(np.argmin(np.abs(d["t"] - c["beat_time"])))
    cap = cv2.VideoCapture(f"{os.environ.get('AQA_DATA', 'data')}/GY_DATABASE/videos_30fps_720p/{v}.mp4")
    cap.set(cv2.CAP_PROP_POS_MSEC, float(d["t"][i]) * 1000); ok, fr = cap.read()
    k, s = d["k2d"][i, :17], d["score"][i, :17]
    for a, b in ED:
        col = (0, 255, 0) if min(s[a], s[b]) > 0.5 else (0, 165, 255) if min(s[a], s[b]) > 0.3 else (0, 0, 255)
        cv2.line(fr, tuple(map(int, k[a])), tuple(map(int, k[b])), col, 3)
    for j in range(17):
        cv2.circle(fr, tuple(map(int, k[j])), 4, (255, 255, 0), -1)
    for j, n in [(9, "Lw"), (10, "Rw"), (7, "Le"), (8, "Re")]:
        cv2.putText(fr, f"{n}{s[j]:.2f}", (int(k[j][0]) + 6, int(k[j][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    x0, y0, x1, y1 = d["bbox"][i]; cx, cy, h = (x0+x1)/2, (y0+y1)/2, (y1-y0)*1.4
    X0, Y0 = int(max(cx - h*0.4, 0)), int(max(cy - h/2, 0)); crop = fr[Y0:int(cy + h/2), X0:int(cx + h*0.4)]
    crop = cv2.resize(crop, (300, int(300 * crop.shape[0] / max(crop.shape[1], 1))))
    cv2.putText(crop, f"{v[:7]} {cnt}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(crop)
H = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
cv2.imwrite(sys.argv[1], np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
