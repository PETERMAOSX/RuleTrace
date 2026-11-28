"""Synthetic choreography for tests: a click-track 'song', a stick-figure dancer, videos with the frame index and
performer id painted into the pixels, and a fake pose model that decodes them. No real person or music involved."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SR = 22050
PERIOD = 0.44
N_UNITS, PER = 4, 8
N_COUNTS = N_UNITS * PER
INTRO = 8                          # beats of music before the routine starts
FPS = 30
W, H = 640, 360
BITS = 16
rng0 = np.random.default_rng(7)
_NB = INTRO + N_COUNTS + 24
ACCENT = np.where(np.arange(_NB) % 4 == 0, 1.0, 0.55) * rng0.choice([0.35, 1.0], _NB, p=[0.3, 0.7])  # periodic + unique
OFFBEAT = rng0.random(_NB) < 0.3                                  # occasional eighth-note clicks make the "melody" unique
CHOREO = rng0.choice([-90, -45, 0, 45, 90], size=(N_COUNTS, 2))  # target elevation (deg) of left / right arm per count
CHOREO[::4] = [90, 90]                                           # recognisable "both arms up" counts


def song(lead_silence: float, total: float) -> np.ndarray:
    y = np.zeros(int(total * SR), np.float32)
    rng = np.random.default_rng(1)
    for k, a in enumerate(ACCENT):
        t = lead_silence + k * PERIOD
        i = int(t * SR)
        if i >= len(y):
            break
        n = int(0.05 * SR)
        if OFFBEAT[k]:
            j = int((t + PERIOD / 2) * SR)
            if j + n < len(y):
                y[j:j + n] += 0.4 * rng.standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / (0.01 * SR)).astype(np.float32)
        burst = a * rng.standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / (0.01 * SR)).astype(np.float32)
        y[i:i + n] += burst[: max(0, min(n, len(y) - i))]
    return 0.3 * y / (np.abs(y).max() + 1e-6)


def arm_angles(t, music_start, lag=0.0, errors=()):
    """Elevation of both arms at time t for a performer whose counts are `lag` s late; `errors` = counts done wrong."""
    beat0 = music_start + INTRO * PERIOD + lag
    tgt = CHOREO.astype(float).copy()
    for c in errors:
        tgt[c] = [-90, -90]
    x = (t - beat0) / PERIOD
    if x <= -1:
        return np.array([-90.0, -90.0])
    if x <= 0:
        f = 0.5 - 0.5 * np.cos(np.pi * (x + 1))
        return np.array([-90.0, -90.0]) * (1 - f) + tgt[0] * f
    if x >= N_COUNTS - 1:
        return tgt[-1] if x < N_COUNTS + 1 else np.array([-90.0, -90.0])
    i = int(np.floor(x)); f = 0.5 - 0.5 * np.cos(np.pi * (x - i))   # smooth motion, exactly on target at each beat
    return tgt[i] * (1 - f) + tgt[i + 1] * f


def bounce(t, music_start, lag=0.0):
    beat0 = music_start + INTRO * PERIOD + lag
    x = (t - beat0) / PERIOD
    return 0.15 * (1 - np.cos(2 * np.pi * x)) if 0 <= x <= N_COUNTS else 0.0


def skeleton(angles, knee=0.0):
    """COCO-17 keypoints in metres (x right, y up), facing the camera."""
    L, R = np.radians(angles)
    P = np.zeros((17, 2))
    P[0] = [0, 1.65]; P[1] = [-0.03, 1.68]; P[2] = [0.03, 1.68]; P[3] = [-0.08, 1.64]; P[4] = [0.08, 1.64]
    P[5] = [0.2, 1.42]; P[6] = [-0.2, 1.42]                        # performer's left shoulder on image right
    P[7] = P[5] + 0.3 * np.array([np.cos(L), np.sin(L)]); P[9] = P[5] + 0.6 * np.array([np.cos(L), np.sin(L)])
    P[8] = P[6] + 0.3 * np.array([-np.cos(R), np.sin(R)]); P[10] = P[6] + 0.6 * np.array([-np.cos(R), np.sin(R)])
    P[11] = [0.12, 0.92]; P[12] = [-0.12, 0.92]; P[13] = [0.13 + knee, 0.5]; P[14] = [-0.13 - knee, 0.5]; P[15] = [0.14, 0.08]; P[16] = [-0.14, 0.08]
    return P


def write_video(path: Path, performer: int, music_start: float, total: float, lag=0.0, errors=()):
    path = Path(path); tmp = path.with_suffix(".tmp.mp4"); wav = path.with_suffix(".wav")
    wavfile.write(wav, SR, song(music_start, total))
    n = int(total * FPS)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", str(tmp)],
                         stdin=subprocess.PIPE)
    bw = W // BITS
    for k in range(n):
        fr = np.full((H, W, 3), 90, np.uint8)
        for b in range(BITS):
            if (k >> b) & 1:
                fr[0:40, b * bw:(b + 1) * bw] = 255
            else:
                fr[0:40, b * bw:(b + 1) * bw] = 0
            if (performer >> b) & 1:
                fr[40:80, b * bw:(b + 1) * bw] = 255
            else:
                fr[40:80, b * bw:(b + 1) * bw] = 0
        # draw the dancer so the report thumbnails show something
        P = skeleton(arm_angles(k / FPS, music_start, lag, errors), bounce(k / FPS, music_start, lag))
        px = (np.c_[P[:, 0] * 120 + W / 2, (2.0 - P[:, 1]) * 120 + 100]).astype(int)
        for a, b in [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]:
            import cv2
            cv2.line(fr, tuple(px[a]), tuple(px[b]), (40, 200, 255), 4)
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-i", str(wav), "-c:v", "copy", "-c:a", "aac", "-shortest", str(path)], check=True)
    tmp.unlink(); wav.unlink()
    return path


PERFORMERS: dict = {}   # id -> dict(music_start, lag, errors)


def decode_bits(fr, row):
    bw = W * fr.shape[1] // W // BITS
    y0 = int(row * fr.shape[0] / H) + 5
    v = 0
    for b in range(BITS):
        if fr[y0:y0 + 20, b * bw + 4:(b + 1) * bw - 4].mean() > 128:
            v |= 1 << b
    return v


class FakePoseModel:
    """Same call contract as rtmlib.Wholebody3d: frame -> (k3d, score, _, k2d), each with a leading person axis."""

    def __call__(self, fr):
        sx, sy = fr.shape[1] / W, fr.shape[0] / H
        k = decode_bits(fr, 0); pid = decode_bits(fr, 40)
        cfg = PERFORMERS[pid]
        P = skeleton(arm_angles(k / FPS, cfg["music_start"], cfg["lag"], cfg["errors"]), bounce(k / FPS, cfg["music_start"], cfg["lag"]))
        k2 = np.zeros((133, 2), np.float32); k3 = np.zeros((133, 3), np.float32); sc = np.zeros(133, np.float32)
        k2[:17] = np.c_[(P[:, 0] * 120 + W / 2) * sx, ((2.0 - P[:, 1]) * 120 + 100) * sy]
        k3[:17] = np.c_[P[:, 0], -P[:, 1], np.zeros(17)]
        sc[:17] = 0.95
        return k3[None], sc[None], None, k2[None]


def rules():
    """One rule per 'both arms up' count + a few one-arm rules and a visual-only rule."""
    inst = []
    for c in range(N_COUNTS):
        u, b = c // PER + 1, c % PER + 1
        L, R = CHOREO[c]
        if c % 4 == 0 or c % 7 == 3:
            inst.append(dict(rule_id=f"S{c:02d}", eight=u, beat=b, count=f"{u}-{b}", part="arm", temporal="F",
                             text=f"第{b}拍：左臂与水平面成{L}°，右臂成{R}°", source=dict(document="synthetic.pdf", pages="1"),
                             predicates=[dict(signal="elev", args=["L_arm"], op="approx", value=float(L), tol=15.0),
                                         dict(signal="elev", args=["R_arm"], op="approx", value=float(R), tol=15.0)],
                             visual="", side="front", window_beats=[-0.5, 0.5]))
    inst.append(dict(rule_id="V00", eight=1, beat=2, count="1-2", part="whole", temporal="F", text="面带微笑",
                     source=dict(document="synthetic.pdf", pages="1"), predicates=[], visual="面带微笑", side="front"))
    return inst
