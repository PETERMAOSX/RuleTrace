"""Build a choreography pack from recordings of the same routine set to the same music.

Inputs: the reference recording (whose audio defines the music clock), a few more recordings of the routine (any
quality; used only for the label-free consensus template and the routine start), the demonstration recording that the
rule document was made from (the exemplar), and the expanded rule instances.
No grades are needed.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import audio, grounding, pose as posemod
from .compiler.calibrate import calibrate
from .signals import signals_from_pose
from .stl import GateConfig, Signals

KEEP = ("t", "k2d", "k3d", "score", "bbox", "valid")


def slim_pose(P) -> dict:
    """Body keypoints only (COCO-17); face and hand keypoints are dropped before anything is distributed."""
    out = {k: np.asarray(P[k]) for k in KEEP if k in P}
    for k in ("k2d", "k3d", "score"):
        out[k] = out[k][:, :17]
    return out


def build_pack(out_dir, ref_video, recordings: list, exemplar_video, rules_json, n_units, per_unit=8, approx_period=0.44,
               title="", document=None, pose_dir=None, pose_model=None, calibrate_rules=True, copy_exemplar_video=False,
               gate=None, layout=None, n_lag=32):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    work = Path(pose_dir or out / "_work"); work.mkdir(parents=True, exist_ok=True)
    n_counts = n_units * per_unit
    vids = {Path(v).stem: Path(v) for v in [ref_video, exemplar_video, *recordings]}
    ref, ex = Path(ref_video).stem, Path(exemplar_video).stem

    # 1. music clock
    y_ref = audio.load_audio(vids[ref], work)
    env = audio.envelope(y_ref); np.save(out / "music_envelope.npy", env)
    phase, period = audio.estimate_beat_grid(y_ref, approx=approx_period, n_lag=n_lag)
    print(f"beat period {period:.5f} s ({60 / period:.2f} BPM), phase {phase:.3f} s")

    # 2. pose + offsets
    poses, offs, durs = {}, {}, {}
    for k, v in vids.items():
        npz = work / f"{k}.npz"
        if not npz.exists():
            print("pose", k, flush=True); posemod.extract(v, npz, model=pose_model)
        poses[k] = dict(np.load(npz))
        y = audio.load_audio(v, work)
        offs[k], corr, _ = audio.sync_to_reference(env, y)
        durs[k] = len(y) / audio.SR
        print(f"{k}: offset {offs[k]:+.3f} s, corr {corr:.2f}")

    # 3. routine start on the reference clock (consensus motion onset, snapped to the beat grid)
    curves = []
    for k, P in poses.items():
        t, e = grounding.limb_energy(P["t"], P["k2d"], P["score"]); curves.append((t - offs[k], e))
    loc = grounding.locate_routine(curves, phase, period, n_counts)
    print("routine on the reference clock:", loc)

    # 4. label-free consensus template (seeded with the reference recording)
    sigs = {k: signals_from_pose(P) for k, P in poses.items()}
    starts = {k: loc["routine_start_ref"] + offs[k] for k in sigs}
    Tf, Tm, _ = grounding.build_template(sigs, starts, period, n_counts, seed_key=ref)
    np.savez_compressed(out / "template.npz", Tf=Tf.astype(np.float32), Tm=Tm.astype(np.float32))

    # 5. exemplar: count windows + pose, then exemplar-anchored rule calibration
    A = grounding.align_routine(sigs[ex], starts[ex], period, n_counts, Tf, Tm, durs[ex], per=per_unit)
    (out / "exemplar_counts.json").write_text(json.dumps(A["counts"], indent=0))
    np.savez_compressed(out / "exemplar_pose.npz", **slim_pose(poses[ex]))
    R = json.loads(Path(rules_json).read_text(encoding="utf-8"))
    inst = R["instances"] if isinstance(R, dict) else R
    log = []
    if calibrate_rules:
        sg = Signals(sigs[ex], poses[ex]["k2d"].astype(float), gate=gate or GateConfig())
        inst, log = calibrate(inst, sg, A["counts"])
    (out / "rules.json").write_text(json.dumps(dict(version="calibrated" if calibrate_rules else "as-compiled", n_instances=len(inst),
                                                   calibration=dict(exemplar=ex, n_adjusted_atoms=len(log), log=log),
                                                   instances=inst), ensure_ascii=False, indent=1), encoding="utf-8")
    files = dict(music_envelope="music_envelope.npy", template="template.npz", rules="rules.json",
                 exemplar_pose="exemplar_pose.npz", exemplar_counts="exemplar_counts.json")
    if copy_exemplar_video:
        shutil.copy(vids[ex], out / "exemplar.mp4"); files["exemplar_video"] = "exemplar.mp4"
    manifest = dict(name=out.name, title=title, version="1",
                    music=dict(sr=audio.SR, hop=audio.HOP, beat_period=period, beat_phase_ref=phase,
                               routine_start_ref=loc["routine_start_ref"], min_corr=0.3),
                    structure=dict(n_units=n_units, counts_per_unit=per_unit, unit_name={"zh": "八拍", "en": "eight-count"}),
                    alignment=dict(max_lag=0.8, lam=0.25, step=1 / 15),
                    gate=dict(enabled=True, ratio=0.55, vis=0.5),
                    scoring=dict(weights=dict(rule=0.5, rhythm=0.25, form=0.25), rule_temperature=0.5),
                    document=document or {}, layout=layout or {}, files=files)
    (out / "pack.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
