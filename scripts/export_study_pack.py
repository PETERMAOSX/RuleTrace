"""Package the frozen artefacts of the aerobics study into a distributable choreography pack.

Run on the machine that holds the study outputs (the layout of aqa_v2/outputs). What goes out:
  - music_envelope.npy   onset envelope of the reference track (not the music)
  - template.npz         label-free consensus template (averaged bone directions, no individual is recoverable)
  - rules.json           calibrated rule instances (contains sentences of the rule document -> needs its owner's consent)
  - exemplar_pose.npz    COCO-17 body keypoints of the demonstration (face/hand points dropped)
  - exemplar_counts.json the demonstration's count windows
  - drs.json             learned calibration, anonymised: routine ids -> r01.., grades removed (only LOO residuals kept)
What never goes out: videos, audio, learner names/ids, grades, per-learner pose.

    python scripts/export_study_pack.py --root /path/to/aqa_v2 --out packs/aerobics_v1 [--drs demo/learn/drs_deploy.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruletrace import audio  # noqa: E402
from ruletrace.build import slim_pose  # noqa: E402


def anonymise_drs(dep):
    ids = sorted(dep["loo"]); alias = {v: f"r{i + 1:02d}" for i, v in enumerate(ids)}
    res = {alias[v]: float(abs(dep["teacher"][v] - dep["loo_pred"][v])) for v in ids}
    return dict(config=dep["config"], names=dep["names"], scale0=dep["scale0"], full=dep["full"],
                loo={alias[v]: dep["loo"][v] for v in ids}, loo_residual=res, loo_MAE=dep["loo_MAE"],
                cvplus=dict(coverage=dep["cvplus"]["coverage"], width=dep["cvplus"]["width"]), clip=[50, 100], n_train=len(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="Gym_003_100"); ap.add_argument("--exemplar", default="Gym_005_100")
    ap.add_argument("--rules", default="rules/rules_v1_cal.json"); ap.add_argument("--drs")
    ap.add_argument("--title", default="健美操"); ap.add_argument("--document", default="完整动作标准.pdf")
    ap.add_argument("--exemplar-video", help="demonstration video (same clock as its pose); re-encoded to 480p with the "
                                             "study's audio track muxed in, and offered as the demo's example")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import librosa
    y, _ = librosa.load(root / f"outputs/s1/wav/{a.ref}.wav", sr=audio.SR, mono=True)
    np.save(out / "music_envelope.npy", audio.envelope(y))
    I = json.loads((root / "outputs/s2_interval.json").read_text())
    tpl = np.load(root / "outputs/s3_template.npz")
    np.savez_compressed(out / "template.npz", Tf=tpl["Tf"].astype(np.float32), Tm=tpl["Tm"].astype(np.float32))
    R = json.loads((root / a.rules).read_text(encoding="utf-8"))
    R.pop("corrections", None)
    if "calibration" in R:
        R["calibration"] = {k: v for k, v in R["calibration"].items() if k != "exemplar"}
    (out / "rules.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "exemplar_pose.npz", **slim_pose(np.load(root / f"outputs/s2_pose/{a.exemplar}.npz")))
    A = json.loads((root / "outputs/s3_alignment.json").read_text())["videos"][a.exemplar]["counts"]
    (out / "exemplar_counts.json").write_text(json.dumps(A))
    files = dict(music_envelope="music_envelope.npy", template="template.npz", rules="rules.json",
                 exemplar_pose="exemplar_pose.npz", exemplar_counts="exemplar_counts.json")
    manifest_extra = {}
    if a.exemplar_video:
        import subprocess
        # the 30 fps / 720p copies have no audio: take the track extracted in S1 (same timeline)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.exemplar_video, "-i", str(root / f"outputs/s1/wav/{a.exemplar}.wav"),
                        "-map", "0:v", "-map", "1:a", "-vf", "scale=-2:480", "-r", "30", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "28", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out / "exemplar.mp4")], check=True)
        files["exemplar_video"] = files["example_video"] = "exemplar.mp4"
        manifest_extra = dict(exemplar_pose_height=720)   # pose was estimated on the 720p copy
    if a.drs:
        (out / "drs.json").write_text(json.dumps(anonymise_drs(json.loads(Path(a.drs).read_text()))))
        files["drs"] = "drs.json"
    manifest = dict(name=out.name, title=a.title, version="1",
                    music=dict(sr=audio.SR, hop=audio.HOP, beat_period=I["beat_period"], beat_phase_ref=I.get("beat_phase_ref"),
                               routine_start_ref=I["routine_start_ref"], min_corr=0.3),
                    structure=dict(n_units=I["n_eight"], counts_per_unit=8, unit_name={"zh": "八拍", "en": "eight-count"}),
                    alignment=dict(max_lag=0.8, lam=0.25, step=1 / 15), gate=dict(enabled=True, ratio=0.55, vis=0.5),
                    scoring=dict(weights=dict(rule=0.5, rhythm=0.25, form=0.25), rule_temperature=0.5),
                    document=dict(name=a.document), files=files, **manifest_extra)
    (out / "pack.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    from ruletrace.pack import Pack
    errs = Pack(out).check()
    print("pack written to", out, "| problems:", errs or "none")


if __name__ == "__main__":
    main()
