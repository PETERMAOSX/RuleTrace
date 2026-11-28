# Choreography pack format

A pack holds everything that is fixed for one choreography. RuleTrace assesses any recording of that choreography
against it, with no training data.

```
packs/<name>/
  pack.json              manifest (below)
  music_envelope.npy     float32 (N,)    z-normalised onset envelope of the reference track (sr 22050, hop 256)
  template.npz           Tf (C,4,8,3), Tm (C,4,8)   consensus template: bone directions at 4 sub-beat positions per count
  rules.json             {"instances": [...]}       compiled, audited, exemplar-calibrated rule instances
  exemplar_pose.npz      t, k2d, k3d, score, bbox   COCO-17 body keypoints of the demonstration recording
  exemplar_counts.json   [{count, start, end, beat_time, status, ...}]   the demonstration's count windows
  drs.json               (optional) learned calibration to a teacher's scale, anonymised
  exemplar.mp4           (optional) demonstration video; without it the report shows the demonstration as a skeleton
```

C = number of counts = `n_units × counts_per_unit` (the study routine: 28 eight-counts = 224 counts).

## pack.json

```json
{
  "name": "aerobics_v1",
  "title": "健美操",
  "music":     {"sr": 22050, "hop": 256, "beat_period": 0.43464, "routine_start_ref": 1.89, "min_corr": 0.3},
  "structure": {"n_units": 28, "counts_per_unit": 8, "unit_name": {"zh": "八拍", "en": "eight-count"}},
  "alignment": {"max_lag": 0.8, "lam": 0.25, "step": 0.0667},
  "gate":      {"enabled": true, "ratio": 0.55, "vis": 0.5},
  "scoring":   {"weights": {"rule": 0.5, "rhythm": 0.25, "form": 0.25}, "rule_temperature": 0.5},
  "document":  {"name": "完整动作标准.pdf"},
  "files":     {"music_envelope": "music_envelope.npy", "template": "template.npz", "rules": "rules.json",
                "exemplar_pose": "exemplar_pose.npz", "exemplar_counts": "exemplar_counts.json", "drs": "drs.json"}
}
```

* `routine_start_ref`: the music time (seconds on the reference track's clock) of the first count. In a new recording
  this becomes `routine_start_ref + offset`, where `offset` comes from cross-correlating onset envelopes.
* `exemplar_pose_height`: frame height the exemplar's keypoints refer to, when `exemplar.mp4` is a smaller copy.
* `max_lag` / `lam` / `step`: search range of a performer's lead/lag (s), smoothness weight per second of lag change,
  and lag resolution of the Viterbi alignment.
* `gate`: viewpoint/visibility gate. A rule becomes `?` when the performer is side-on (shoulder width / torso length
  below `ratio` × the performer's own frontal value) or the keypoints it needs are not visible.

## Rule instances

```json
{"rule_id": "R07", "count": "3-7", "eight": 3, "beat": 7, "part": "arm", "temporal": "F",
 "text": "第 7 拍 左手叉腰 …",                       // the document sentence (shown in the report)
 "source": {"document": "完整动作标准.pdf", "pages": "1-7"},
 "predicates": [{"signal": "dist", "args": ["L_wrist", "waist_L"], "op": "le", "value": 0.35}],
 "visual": "",                                       // requirement the predicate library cannot express (MLLM / human)
 "window_beats": [-0.5, 0.5]}
```

Signals, arguments and operators are listed in `ruletrace/compiler/predicate_library_zh.md` and validated by
`ruletrace.predicates.validate`. `{"any_of": [[...], [...]]}` expresses "either group" (each group is a conjunction).
`temporal` is `F` (at some instant of the count window) or `G` (throughout it).

## How to make one

* From recordings: `ruletrace build-pack --ref ref.mp4 --exemplar demo.mp4 --recordings a.mp4 b.mp4 --rules rules.json --units 28 --out packs/my_routine`
  (needs no grades; a few recordings of any quality are enough for the consensus template).
* Rules from the document: `ruletrace compile` (MLLM) → audit → `ruletrace expand` → calibrated inside `build-pack`.
* From the study's server outputs: `scripts/export_study_pack.py`.

Check a pack with `ruletrace check-pack packs/<name>`.
