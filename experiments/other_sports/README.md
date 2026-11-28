# Other sports (generality tests)

All scripts are in `code/` (flat, as run; experiment-specific variants in `code/e1`, `e2g`, `e3`, `e6`, `rg`).
Data paths come from `AQA_DATA`; datasets must be downloaded from their original sources.

| Dataset | Source | Rule document (ours) | Main scripts |
|---|---|---|---|
| FineDiving | Xu et al., CVPR 2022 | `rule_documents/跳水动作执行评价标准_FineDiving.pdf` | `dive_eval.py`, `analyze_fd.py`, `mllm_fd.py`, `e3/` (DRS), `e5_tsa_exec.py` (TSA at 25–200 dives) |
| MTL-AQA (diving) | Parmar & Morris, CVPR 2019 | same as FineDiving | `extract_clips.py`, `mtlaqa_eval.py`, `phase_detect.py` |
| AQA-7 (diving, vault, trampoline) | Parmar & Morris, WACV 2019 | `rule_documents/跳马与蹦床动作执行评价标准_AQA7.pdf` | `aqa7_eval.py`, `analyze_aqa7.py` |
| UNLV figure skating, Fis-V | Parmar & Morris 2017; Xu et al. 2019 | `rule_documents/花样滑冰单人短节目执行评价标准_UNLV_FisV.pdf` | `skate_eval.py`, `fisv_eval.py` |
| RG (rhythmic gymnastics) | Zeng et al., ACM MM 2020 | `rule_documents/艺术体操个人项目执行评价标准_RG.pdf` | `rg/compile_xds.py`, `rg/rg_eval.py`, `rg/mllm_rg.py` |
| QEVD-FIT-COACH | Panchal et al., 2024 | `rule_documents/居家健身动作执行评价标准_QEVD.pdf` | `qevd_eval.py`, `analyze_qevd.py`, `mllm_qevd.py`, `label_feedback.py` |
| EgoExo-Fitness | Li et al., ECCV 2024 | `rule_documents/健身动作要点评价标准_EgoExo.pdf` | `compile_egoexo.py`, `egoexo_*.py`, `mllm_egoexo.py`, `make_audit.py` |

* Compilation for all datasets: `compile_xds.py` → `compiled_to_rules.py`; raw compiler outputs in `compiler_outputs/`,
  audited rule sets in `compiled_rules/` (`gold_*.json` are the hand-written reference sets used to score the compiler).
* Pose: `pose_wb3d.py` (RTMW3D; on diving also on the person rotated by 90/180/270°), `pose_frames.py`.
* Supervised comparison of the learned scoring: `drs_xds.py`, `e3/`, `e7_*.py`; MLLM judges: `e6/`.
* Domain signals beyond the aerobics predicate library: `signal_library_xds.md` (`signal_library_e2.md`: variant used in E2).
* `e5_aero_prep.py` prepares CoRe on the aerobics recordings and needs the private grade table (`AQA_GRADES`).

The rule documents were written by the authors from the public rules (World Aquatics, FIG, ISU) and the datasets'
own instructions; they contain no images. Dataset media and annotations are not redistributed.
