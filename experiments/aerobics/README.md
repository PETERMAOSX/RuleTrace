# Aerobics study (target setting)

Environment: `AQA_DATA` must contain `aqa_v2/` (outputs), `GY_DATABASE/videos_30fps_720p/` (recordings) and the rule
document; `AQA_GRADES` points to the private grade table. Recordings are named `R01`…`R32`: run
`make_private_ids.py` once on the data machine to create the table and id-named links (outputs produced under the old
file names must be regenerated or renamed accordingly). Run from `study/` (scripts import `common.py`). The MLLM runs
locally through Ollama (`--url`). Shell orchestration scripts of our servers are not included.

| Paper | Script(s) |
|---|---|
| Music sync, beat grid, routine start | `study/s1_audio_align.py`, `study/s2_interval.py`, `study/common.py` |
| Pose (RTMW3D) / MotionBERT ablation | `study/s2_pose.py` / `study/s2b_motionbert.py` |
| Count alignment (Viterbi, DBA template) | `study/s3_align.py`, `study/s3_viz.py` |
| RQ1 grounding vs. frame-accurate screenshots | `study/eval_pdf_anchors.py` |
| RQ1 rule compilation, audit, expansion | `study/s4_compile.py`, `study/s4_compile_e1.py`, `study/eval_compiler.py`, `study/validate_rules.py`, `corrections_v1.json`, `study/s4_expand.py`, `predicate_library.md` |
| Exemplar calibration | `study/s5_calibrate.py` |
| STL evaluation, gating | `study/s5_stl.py`, `study/posefeat.py` |
| MLLM visual checks + feedback, number grounding audit | `study/s5b_mllm.py`, `study/eval_grounding.py` |
| RQ2 routine scores, form vs. exemplar | `study/s6_score.py`, `study/form_exemplar.py`, `study/eval_e1_all.py` |
| RQ2 MLLM-as-judge baseline | `study/base_mllm_direct.py` |
| RQ2 ablations, shuffled-rule control | `study/ablate_*.py`, `study/control_shuffle.py`, `tools/eval_dev_variants.py` |
| RQ3 count-level verdicts vs. annotators | `study/make_annot_kit*.py`, `study/eval_annotations.py`, `study/eval_multi_annot.py` |
| Few-shot learning (DRS), baselines, CV+ | `learning/dump_atoms.py`, `learning/learn_diff.py`, `learning/drs_infer.py`, `learning/learn_calib.py`, `learning/learn_baselines.py` |
| Figure/number collection, teacher report | `study/paper_data.py`, `study/fig_data*.py`, `study/fig_tease.py`, `study/s6_report.py` |

`learning/drs_infer.py` (run as a script) writes `drs_deploy.json`; turn it into a publishable, anonymised
`drs.json` with `scripts/export_study_pack.py --drs ...`.
