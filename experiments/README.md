# Experiments (research code)

This folder is the code that produced the paper's numbers, kept close to how it was run. It is **not** needed to use
RuleTrace (that is the `ruletrace` package) and it expects the data layout of our servers. Data paths are read from
`AQA_DATA` (default `./data`).

* `aerobics/` — the target setting (aerobics routine, 28 eight-counts). The classroom recordings, the course's rule
  document and the teacher's grades are **not** released (see `docs/PRIVACY.md`); these scripts document exactly what
  was computed.
* `other_sports/` — the tests on eight public datasets. The rule documents we wrote for them and the compiled rules
  are included; the datasets must be downloaded from their original sources.

Recordings are referred to by sequential ids `R01`…`R32`; their grades live in a private csv (`AQA_GRADES`, created by
`aerobics/make_private_ids.py` on the data machine) and are never part of the repository.

Rule set v1.1 (used for all aerobics numbers of the paper). An earlier version of `aerobics/study/s4_expand.py` did not
mirror `waist_L/waist_R`, and mirrored `shoulder_lift` twice (i.e. not at all), for the right-side repeat of a
combination. In the frozen rule set v1 this concerned 6 of 132 instances (R04m@6-5, 6-6; R05m@6-7, 6-8; R06m@7-5;
R07m@7-7). The study code here is the fixed version, and all aerobics experiments of the paper were rerun on the
resulting rule set v1.1 (not to be confused with the item-32 correction noted inside `corrections_v1.json`, which is
already part of v1). `ruletrace.compiler.expand` reproduces every v1.1 instance and the exemplar calibration;
`ruletrace.stl` reproduces every verdict and robustness value of the study (3696/3696 on the 28 evaluated recordings).
Effect of the fix (n = 28, Spearman, 2000-sample bootstrap 95 % CI): rule component 0.78 [0.56, 0.90] -> 0.80
[0.60, 0.90]; fixed-weight total 0.70 [0.41, 0.88] -> 0.70 [0.42, 0.87]; rules as compiled (zero-shot) 0.85 unchanged;
DRS leave-one-out MAE 4.30 -> 4.71 (Spearman 0.81), CV+ 80 % coverage 82 % -> 75 % (width 16.9 -> 17.7).
`packs/aerobics_v1/drs.json` is the anonymised deployment of exactly this model.
