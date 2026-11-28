# Choreography packs

One folder per choreography (format: `docs/PACK_FORMAT.md`). The demo lists every `*/pack.json` it finds.

* `aerobics_v1/` — the routine of the study (28 eight-counts, 224 counts, 132 rule instances, rules v1.1).
  Built from the study's frozen artefacts with `scripts/export_study_pack.py`; the rule document's sentences and the
  demonstration's body keypoints are included with their owners' permission. `drs.json` is the anonymised learned
  calibration (ids r01…, residuals only, no grades): the paper's DRS model on rules v1.1. The demonstration video (`exemplar.mp4`)
  is not distributed in this repository, because it shows a real person and contains the course music. Without it the
  pack still works: reports compare with the demonstration's skeleton instead of video clips. If you have the video, put
  it at `packs/aerobics_v1/exemplar.mp4`.

Check a pack with `ruletrace check-pack packs/<name>`; build one for a new routine with `ruletrace build-pack --help`.
