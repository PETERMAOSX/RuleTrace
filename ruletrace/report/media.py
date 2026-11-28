"""Frames, crops and GIF clips for the report. A frame source is either the video or a skeleton rendered from pose
(used for the demonstration when its video is not distributed, or for the performer in privacy mode)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
VCOL = {"T": (47, 158, 107), "F": (209, 69, 59), "?": (183, 121, 31), "visual": (120, 120, 125), None: (90, 90, 95)}
FONT_CANDIDATES = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/PingFang.ttc",
                   "C:/Windows/Fonts/msyh.ttc"]


def font(sz):
    for f in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            continue
    return ImageFont.load_default()


class VideoSource:
    """Sequential frame reader with a cached position (fast for monotone times)."""

    def __init__(self, path, pose_height=None):
        """pose_height: frame height the pose coordinates refer to (frames are resized to it when they differ)."""
        self.cap = cv2.VideoCapture(str(path)); self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0; self.pos = -1; self.fr = None
        self.pose_height = pose_height

    def at(self, t):
        k = max(int(round(t * self.fps)), 0)
        if k < self.pos or k > self.pos + 45:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k); self.pos = k - 1
        while self.pos < k:
            ok, fr = self.cap.read()
            if not ok:
                return self.fr if self.fr is not None else np.full((720, 1280, 3), 40, np.uint8)
            if self.pose_height and fr.shape[0] != self.pose_height:
                fr = cv2.resize(fr, (int(round(fr.shape[1] * self.pose_height / fr.shape[0])), int(self.pose_height)))
            self.fr = fr; self.pos += 1
        return self.fr


class SkeletonSource:
    """Renders the COCO-17 skeleton of a pose track on a plain canvas, in the original pixel coordinates."""

    def __init__(self, pose, color=(255, 210, 0), bg=(36, 36, 40)):
        self.t, self.k, self.s = np.asarray(pose["t"]), np.asarray(pose["k2d"])[:, :17], np.asarray(pose["score"])[:, :17]
        ok = np.isfinite(self.k).all(-1)
        xmax = np.nanmax(np.where(ok, self.k[..., 0], np.nan)) if ok.any() else 1280
        ymax = np.nanmax(np.where(ok, self.k[..., 1], np.nan)) if ok.any() else 720
        self.W, self.H = int(max(xmax * 1.05, 640)), int(max(ymax * 1.05, 360))
        self.color, self.bg = color, bg

    def at(self, t):
        i = int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))
        img = np.full((self.H, self.W, 3), self.bg, np.uint8)
        k, s = self.k[i], self.s[i]
        th = max(2, int(self.H / 160))
        for a, b in LIMBS:
            if s[a] > 0.3 and s[b] > 0.3 and np.isfinite(k[[a, b]]).all():
                cv2.line(img, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), self.color, th, cv2.LINE_AA)
        for j in range(17):
            if s[j] > 0.3 and np.isfinite(k[j]).all():
                cv2.circle(img, tuple(int(v) for v in k[j]), th + 1, (255, 255, 255), -1, cv2.LINE_AA)
        return img


def bbox_track(pose):
    """t -> performer box, median-smoothed over ~1 s to avoid jitter."""
    t, b = np.asarray(pose["t"]), np.asarray(pose["bbox"]); ok = ~np.isnan(b).any(1)
    tt, bb = t[ok], b[ok]
    if len(tt) == 0:
        return lambda x: np.array([0, 0, 640, 360], float)

    def f(x):
        i = np.searchsorted(tt, x)
        lo, hi = max(i - 8, 0), min(i + 8, len(tt))
        return np.median(bb[lo:max(hi, lo + 1)], 0)
    return f


def crop(fr, bb, W=180, H=280):
    x0, y0, x1, y1 = bb; cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, max((y1 - y0) * 1.3, 10); w = h * W / H
    M = np.float32([[W / w, 0, W / 2 - cx * W / w], [0, H / h, H / 2 - cy * H / h]])
    return cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_AREA, borderValue=(30, 30, 30))


def tile(src, t, W=150, H=250):
    """src = (frame source, bbox track)."""
    return crop(src[0].at(t), src[1](t), W, H)


def _q(img, n=128):
    return img.quantize(colors=n, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)


def unit_gifs(gdir: Path, stu, ex, unit, cs_stu, cs_ex, verd, ruled, per=8, fps=10, labels=("学员", "标准示范")):
    """(i) side-by-side GIF of one unit with a per-count verdict bar; (ii) one small GIF per ruled count."""
    f_lab, f_s = font(18), font(13)
    c0, c7 = cs_stu[f"{unit}-1"], cs_stu[f"{unit}-{per}"]; e0 = cs_ex[f"{unit}-1"]
    pad = 0.6; t0, t1 = c0["start"] - pad, c7["end"] + pad; dt_ex = e0["start"] - c0["start"]
    W, H = 180, 280
    n = max(int(round((t1 - t0) * fps)), 1)
    times = [t0 + k / fps for k in range(n)]
    A = [crop(stu[0].at(t), stu[1](t), W, H) for t in times]
    B = [crop(ex[0].at(t + dt_ex), ex[1](t + dt_ex), W, H) for t in times]
    frames = []
    for k, ts in enumerate(times):
        if ts < c0["start"] or ts >= c7["end"]:
            continue
        b = min(per, max(1, int((ts - c0["start"]) / ((c7["end"] - c0["start"]) / per)) + 1))
        img = Image.fromarray(cv2.cvtColor(np.hstack([A[k], np.full((H, 4, 3), 255, np.uint8), B[k]]), cv2.COLOR_BGR2RGB))
        canvas = Image.new("RGB", (img.width, img.height + 30), (250, 250, 248)); canvas.paste(img, (0, 0))
        d = ImageDraw.Draw(canvas)
        d.text((6, 4), f"{unit}-{b}", font=f_lab, fill=(255, 220, 0), stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((6, img.height - 20), labels[0], font=f_s, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((img.width // 2 + 8, img.height - 20), labels[1], font=f_s, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        cw = img.width / per
        for j in range(per):
            col = VCOL.get(verd.get(f"{unit}-{j + 1}"))
            x0 = int(j * cw) + 2; x1 = int((j + 1) * cw) - 2; y0 = img.height + 6; y1 = img.height + 24
            d.rectangle([x0, y0, x1, y1], fill=col if j + 1 == b else tuple(int(0.35 * c + 0.65 * 235) for c in col),
                        outline=(30, 30, 30) if j + 1 == b else None, width=2)
            d.text(((x0 + x1) // 2 - 4, y0 + 1), str(j + 1), font=f_s, fill=(255, 255, 255) if j + 1 == b else (60, 60, 60))
        frames.append(_q(canvas))
    if frames:
        frames[0].save(gdir / f"e{unit:02d}.gif", save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    for cnt in ruled:
        c = cs_stu[cnt]
        if c["status"] == "out_of_video":
            continue
        ks = [k for k, ts in enumerate(times) if abs(ts - c["beat_time"]) <= 0.55]
        fr = []
        for k in ks:
            a = cv2.resize(A[k], (120, 187), interpolation=cv2.INTER_AREA); bb = cv2.resize(B[k], (120, 187), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(cv2.cvtColor(np.hstack([a, np.full((187, 3, 3), 255, np.uint8), bb]), cv2.COLOR_BGR2RGB))
            if abs(times[k] - c["beat_time"]) <= 0.5 / fps:
                ImageDraw.Draw(img).rectangle([0, 0, img.width - 1, img.height - 1], outline=(255, 210, 0), width=3)
            fr.append(_q(img, 96))
        if fr:
            fr[0].save(gdir / f"c{cnt}.gif", save_all=True, append_images=fr[1:], duration=int(1000 / fps), loop=0)
