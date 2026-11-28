"""Contact sheet of frames at given beat indices (reference axis) for one video."""
import os
import sys, json, cv2, numpy as np
v, k_from, k_to, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
I = json.load(open("outputs/s2_interval.json"))
off = I["videos"][v]["offset_sec"]; ph, per = I["beat_phase_ref"], I["beat_period"]
cap = cv2.VideoCapture(f"{os.environ.get('AQA_DATA', 'data')}/GY_DATABASE/videos_30fps_720p/{v}.mp4")
tiles = []
for k in range(k_from, k_to + 1):
    t = ph + k * per + off
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000); ok, fr = cap.read()
    if not ok: fr = np.zeros((720, 1280, 3), np.uint8)
    fr = cv2.resize(fr, (480, 270))
    cv2.rectangle(fr, (0, 0), (480, 34), (0, 0, 0), -1)
    cv2.putText(fr, f"beat k={k}  t={t:.2f}s", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    tiles.append(fr)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
