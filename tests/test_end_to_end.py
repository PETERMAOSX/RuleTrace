"""Build a pack from synthetic recordings and assess a performer who is late and gets some counts wrong."""
import json

import numpy as np
import pytest

import synth
from ruletrace.build import build_pack
from ruletrace.pack import Pack
from ruletrace.pipeline import analyze


@pytest.fixture(scope="module")
def pack_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    total = synth.INTRO * synth.PERIOD + synth.N_COUNTS * synth.PERIOD + 6
    specs = {1: dict(music_start=1.0, lag=0.0, errors=()), 2: dict(music_start=2.3, lag=0.0, errors=()),
             3: dict(music_start=0.4, lag=0.05, errors=()), 4: dict(music_start=1.7, lag=-0.04, errors=())}
    synth.PERFORMERS.update(specs)
    vids = {k: synth.write_video(d / f"rec{k}.mp4", k, v["music_start"], total + v["music_start"], v["lag"], v["errors"]) for k, v in specs.items()}
    rules = d / "rules.json"; rules.write_text(json.dumps(dict(instances=synth.rules()), ensure_ascii=False))
    out = build_pack(d / "pack", vids[1], [vids[3], vids[4]], vids[2], rules, synth.N_UNITS, synth.PER,
                     approx_period=synth.PERIOD, title="合成测试", document=dict(name="synthetic.pdf"),
                     pose_model=synth.FakePoseModel(), n_lag=24)
    return out


def test_pack_is_consistent(pack_dir):
    p = Pack(pack_dir)
    assert p.check() == []
    assert abs(p.period - synth.PERIOD) < 0.003
    # the routine starts INTRO beats after the music in the reference recording (music_start = 1.0 s)
    assert abs(p.routine_start_ref - (1.0 + synth.INTRO * synth.PERIOD)) < synth.PERIOD / 2


def test_assessment_finds_lag_and_errors(pack_dir, tmp_path):
    errors = (4, 12, 20)        # counts 1-5, 2-5, 3-5 done with both arms down
    synth.PERFORMERS[9] = dict(music_start=3.1, lag=0.12, errors=errors)
    total = 3.1 + synth.INTRO * synth.PERIOD + synth.N_COUNTS * synth.PERIOD + 5
    v = synth.write_video(tmp_path / "student.mp4", 9, 3.1, total, 0.12, errors)
    rec = analyze(v, pack_dir, tmp_path / "job", pose_model=synth.FakePoseModel(), media="skeleton")
    assert rec["audio_corr"] > 0.5
    ok = [c for c in rec["alignment"]["counts"] if c["status"] == "ok"]
    assert len(ok) >= synth.N_COUNTS - 2
    assert abs(np.median([c["delta"] for c in ok]) - 0.12) < 0.08          # late by ~0.12 s
    verdict = {(e["rule_id"], e["count"]): e["verdict"] for e in rec["stl"]}
    for c in errors:
        cnt = f"{c // synth.PER + 1}-{c % synth.PER + 1}"
        assert verdict[(f"S{c:02d}", cnt)] == "F", cnt
    others = [v for (rid, cnt), v in verdict.items() if rid.startswith("S") and int(rid[1:]) not in errors]
    assert np.mean([v == "T" for v in others]) > 0.9
    assert verdict[("V00", "1-2")] == "visual"
    assert (tmp_path / "job" / "report" / "index.html").exists()
    assert (tmp_path / "job" / "report" / "gif" / "e01.gif").exists()
