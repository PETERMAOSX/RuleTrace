# RuleTrace

<p align="center">Shaoxiong Mao<sup>1</sup>, Yang Lyu<sup>1,*</sup>, Lu Yin<sup>2</sup>, Zhunga Liu<sup>1</sup><br>
<sub><sup>1</sup>School of Automation, Northwestern Polytechnical University, Xi'an, China &nbsp;·&nbsp; <sup>2</sup>School of Physical Education and Health, Shanghai University of International Business and Economics, Shanghai, China &nbsp;·&nbsp; <sup>*</sup>Corresponding author</sub></p>

<p align="center"><a href="https://petermaosx.github.io/RuleTrace/"><b>🌐 Project page</b></a> &nbsp;·&nbsp; <a href="README_zh.md">中文说明</a> &nbsp;·&nbsp; Paper: under review</p>

**Traceable action quality assessment grounded in written rules** — for aerobics and other choreographed routines that
come with a written standard, a fixed piece of music and one choreography for every learner (radio calisthenics,
cheerleading, group fitness, …).

RuleTrace reads the rule document once, compiles every requirement into an executable check on 3D pose, locates every
count of the routine in a learner's video through the music, and returns a report in which **each verdict points to a
sentence of the document and an instant of the video**. No graded videos are needed; with a handful of them it can also
learn the teacher's scale.

<p align="center"><img src="docs/assets/eightcount.gif" width="860" alt="one eight-count of a RuleTrace report"></p>
<p align="center"><sub>One eight-count from the HTML report RuleTrace produced for a student (faces blurred). Left: the
student next to the demonstration, beat by beat, with the verdict of each beat underneath. Right: every ruled beat with
its clip, the sentence of the rule document, the verdict and the measured value.</sub></p>

## How it works

<p align="center"><img src="docs/assets/overview.png" width="900" alt="RuleTrace overview"></p>
<p align="center"><sub>An MLLM compiles each sentence of the rule document into a signal temporal logic formula (1); every
count is located in the video through the music (2); pose signals give each requirement a robustness and a three-valued
verdict (3); and a monotone, traceable score is learned from a few teacher scores if they are available (4).</sub></p>

| Stage | What happens | Module |
|---|---|---|
| Music anchoring | onset-envelope cross-correlation to the reference track; constant-tempo beat grid | `ruletrace.audio` |
| Temporal grounding | count windows = music grid + the performer's own lead/lag, solved exactly by Viterbi (diagonal-band DTW) against a label-free consensus template | `ruletrace.grounding` |
| Rule compilation | a vision-language model translates the document (text + figures) into a fixed predicate library; audited; mirrored sides generated; thresholds anchored on the demonstration | `ruletrace.compiler` |
| Evaluation | Signal Temporal Logic robustness on 3D pose; three-valued verdicts (✔ / ✘ / ?) with a viewpoint and visibility gate | `ruletrace.stl` |
| Scoring | pre-specified aggregation (rules 50 %, rhythm 25 %, form 25 %); optional learned calibration (DRS) with jackknife+ intervals | `ruletrace.scoring`, `ruletrace.drs` |
| Explanation (optional) | an MLLM judges visual-only requirements and words feedback from the measured values; it never scores | `ruletrace.explain` |
| Report | HTML with per-count clips, the document sentence, the measurement and the verdict | `ruletrace.report` |

<p align="center"><img src="docs/assets/timeline.png" width="900" alt="music synchronisation"></p>
<p align="center"><sub>Temporal grounding on a real recording (face blurred): synchronising the soundtrack locates all 28
eight-counts, 224 counts in total, inside the video.</sub></p>

<p align="center"><img src="docs/assets/verdicts.gif" width="640" alt="per-count verdicts"></p>
<p align="center"><sub>Requirement-level verdicts for two students on the same counts, drawn from their measured pose
(teacher scores 100 and 60): green = satisfied, red = violated, grey = no rule on that count.</sub></p>

## Install

```bash
git clone https://github.com/PETERMAOSX/RuleTrace && cd RuleTrace
pip install -e ".[pose,learn]"        # CPU; use ".[gpu,learn]" with CUDA
# system: ffmpeg (and poppler-utils for rule compilation)
```

The pose model (RTMW3D, via [rtmlib](https://github.com/Tau-J/rtmlib)) is downloaded on first use.

## Assess a video

```bash
ruletrace analyze my_routine.mp4 --pack packs/aerobics_v1 --out runs/me
# -> runs/me/report/index.html, runs/me/result.json
```

```python
from ruletrace import Pack
from ruletrace.pipeline import analyze
rec = analyze("my_routine.mp4", Pack("packs/aerobics_v1"), "runs/me", media="skeleton")
print(rec["scores"])     # rule, rhythm, form, total, coverage (+ teacher_pred / interval with a DRS calibration)
```

The video must use the same music as the reference recording (the report warns when the correlation is low) and show the
whole body, preferably from the front. `--media skeleton` renders the performer as a stick figure in the report.

## Choreography packs

Everything fixed for one routine lives in a *pack*: the music's onset envelope (not the music), the consensus
template, the compiled rules, the demonstration's count windows and keypoints, and optionally the learned calibration.
Format and tools: [docs/PACK_FORMAT.md](docs/PACK_FORMAT.md). New routine:

```bash
ruletrace compile rules.pdf --sections '{"1":[1,7],"2":[8,12]}' --out compiled/      # MLLM, see ruletrace/llm.py
# audit compiled/compiled_front.json, write corrections.json, describe the section layout
ruletrace expand compiled/compiled_front.json --layout layout.json --corrections corrections.json --out rules.json
ruletrace build-pack --ref ref.mp4 --exemplar demonstration.mp4 --recordings a.mp4 b.mp4 \
                     --rules rules.json --units 28 --out packs/my_routine
```

The compiler talks to any vision-language model behind Ollama or an OpenAI-compatible server
(`RULETRACE_LLM_BACKEND`, `RULETRACE_LLM_URL`, `RULETRACE_LLM_MODEL`, `RULETRACE_LLM_KEY`); the study used Qwen3.8 (27B)
locally through Ollama.

## Learned calibration (optional)

With a few graded routines, `python -m ruletrace.drs.train atoms.pkl drs.json` learns how the teacher weighs rule
groups, rhythm and form through a smooth version of the evaluator. The score stays monotone in every rule's robustness,
and the export contains no grades or identities. See `experiments/aerobics/learning/` for how the atoms were dumped.

## Online demo

`demo/app.py` is a Gradio app that runs on Hugging Face Spaces, ModelScope Studio or Docker:

```bash
pip install -e ".[demo]" && RULETRACE_PACKS=packs python demo/app.py
python scripts/make_space.py --pack packs/aerobics_v1 --out space/     # ready-to-push Space folder
```

Uploaded videos are deleted as soon as the report is built. Details: [docs/DEPLOY.md](docs/DEPLOY.md).

## Reproducing the paper

`experiments/` holds the research code as it was run: the aerobics study (`experiments/aerobics`) and the tests on
eight public datasets with the rule documents we wrote for them (`experiments/other_sports`). The classroom recordings,
the course's rule document and the grades are not released ([docs/PRIVACY.md](docs/PRIVACY.md)).

## Tests

```bash
pip install -e ".[dev,learn]" && pytest
```

The end-to-end test builds a pack from synthetic recordings (click-track music, a stick-figure dancer, a fake pose
model) and checks that a late performer's lag and wrong counts are found.

## Privacy

Built for classrooms: no learner data is in this repository, packs carry no audio, no learner pose and no grades, and
the demo keeps nothing. Checklist before publishing a pack or a demo: [docs/PRIVACY.md](docs/PRIVACY.md).

## Citation

```bibtex
@article{ruletrace2026,
  title  = {RuleTrace: Traceable Action Quality Assessment Grounded in Written Rules},
  author = {Mao, Shaoxiong and Lyu, Yang and Yin, Lu and Liu, Zhunga},
  year   = {2026},
  note   = {under review}
}
```

## License

Code: Apache-2.0. Third-party models keep their own licences (RTMW3D / rtmlib: Apache-2.0; check the licence of the
vision-language model you use). Public datasets used in `experiments/` are subject to their own terms.
