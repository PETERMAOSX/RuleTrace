"""Cut every annotated MTL-AQA dive (start_frame..end_frame, full 1280x720) out of the whole competition videos with ffmpeg
(some sources are AV1, which the OpenCV build cannot decode). Frame index -> time at the stream frame rate.
Usage: python extract_clips.py <mtlaqa_ann.json> <whole_videos dir> <out dir> [workers]"""
import json, os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
A = json.load(open(sys.argv[1])); VD, OD = sys.argv[2:4]; NW = int(sys.argv[4]) if len(sys.argv) > 4 else 8
FPS = {}
def fps(v):
    if v not in FPS:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", f"{VD}/{v}.mp4"], capture_output=True, text=True).stdout.strip()
        a, b = r.split("/"); FPS[v] = float(a) / float(b)
    return FPS[v]
def job(k):
    v, d = k.split("__"); a = A[k]; out = f"{OD}/{v}/{d}.mp4"
    if os.path.exists(out) or not os.path.exists(f"{VD}/{v}.mp4"): return 0
    os.makedirs(f"{OD}/{v}", exist_ok=True); f = fps(v); n = a["end_frame"] - a["start_frame"] + 1
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a['start_frame'] / f:.3f}", "-i", f"{VD}/{v}.mp4", "-frames:v", str(n), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", f"{OD}/{v}/{d}.tmp.mp4"], check=False)
    if os.path.exists(f"{OD}/{v}/{d}.tmp.mp4"): os.rename(f"{OD}/{v}/{d}.tmp.mp4", out); return 1
    return 0
ks = sorted(A); [fps(v) for v in sorted({k.split("__")[0] for k in ks}) if os.path.exists(f"{VD}/{v}.mp4")]
with ThreadPoolExecutor(NW) as ex:
    done = 0
    for i, r in enumerate(ex.map(job, ks)):
        done += r
        if i % 100 == 0: print(i, done, flush=True)
print("done", done)
