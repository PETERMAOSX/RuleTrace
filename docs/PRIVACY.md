# Data, privacy and release checklist

RuleTrace was developed on classroom recordings of students. None of them may be published, and the code and packs in
this repository are built so that nothing personal has to be.

## What this repository contains / must never contain

| Item | In the repository? | Why |
|---|---|---|
| Student videos, audio, frames, crops | **never** | identifiable minors/students; `.gitignore` blocks video and audio files |
| Student names, IDs, grades | **never** | `scripts/export_study_pack.py` anonymises the calibration (r01…, residuals only) |
| Per-student pose tracks | **never** | biometric; only the demonstration's body keypoints (COCO-17) can go into a pack, with consent |
| The rule document (PDF) of the course | no | owned by its author; a pack only carries the sentences each rule cites → ask the author |
| The reference music | no | copyrighted; a pack carries only its onset envelope (not invertible to audio) |
| Consensus template | yes (in a pack) | averaged bone directions over many recordings; no individual recoverable |
| Rule documents for public datasets (experiments/other_sports/rule_documents) | yes | written by the authors from public rules |
| Public dataset media | no | download from the original sources under their licences |

## Before publishing a pack or a Space

- [x] The demonstration performer agreed to the release of their body keypoints (or leave `exemplar_pose.npz` out and
      ship `template.npz` only; the report then compares with the template).
- [x] The author of the rule document agreed to the release of the cited sentences in `rules.json` and in
      `experiments/aerobics/corrections_v1.json` (the audit notes quote the document).
- [ ] `drs.json` is the anonymised export (no `teacher` field, keys `r01`, `r02`, …), and the school/teacher agreed.
- [ ] No `.mp4/.wav/.jpg` of students anywhere: `git ls-files | grep -Ei '\.(mp4|mov|avi|wav|mp3|jpe?g|png)$'`.
- [ ] Figures in docs/README come from the paper's blurred versions or synthetic data.
- [x] Recordings appear only as `R01`…`R32` in `experiments/`; grades come from a private csv (`AQA_GRADES`).
- [ ] Example videos for the demo: only recordings whose performers gave written consent (or a teacher's own).

## The online demo

* Uploaded videos and all intermediate files (transcode, audio, pose) are deleted as soon as the report is built.
* Reports are deleted after `RULETRACE_KEEP_MINUTES` (default 60) and are reachable only through an unguessable path.
* "Skeleton-only report" renders the performer as a stick figure; the report then contains no video frames.
* With MLLM feedback enabled, frames of the performer are sent to the configured endpoint. Use a self-hosted model, or
  state the provider in the Space description.
