import numpy as np

import ruletrace.drs.infer as infer
from ruletrace import stl
from ruletrace.drs.atoms import routine_record
from ruletrace.drs.train import train_deployable
from test_units import _count, _signals


def _record(elev, grade):
    sg = stl.Signals(_signals(elev))
    R = [dict(rule_id="r", count="1-1", part="arm", temporal="F",
              predicates=[dict(signal="elev", args=["L_arm"], op="approx", value=45, tol=15)])]
    E = stl.evaluate(sg, R, _count())
    counts = [dict(_count()[0], delta=0.01 * (grade % 3))]
    return routine_record(sg, R, E, counts, [0.1 + (100 - grade) / 400], 0.44, score=grade)


def test_drs_train_and_infer_monotone():
    ds = dict(scale=list(stl.SCALE.values()), videos={f"v{i}": _record(e, g) for i, (e, g) in
                                                       enumerate([(45, 95), (40, 90), (35, 85), (30, 80), (20, 72), (10, 65), (0, 60)])})
    dep = train_deployable(ds, n_full=1, n_loo=1, cvplus=False)
    assert set(dep["loo"]) == {f"r{i:02d}" for i in range(1, 8)} and "teacher" not in dep      # anonymised, no grades
    dep["cvplus"] = dict(coverage=0.8, width=10.0)
    hi = infer.score_routine(dep, _record(44, 0))["teacher_pred"]
    lo = infer.score_routine(dep, _record(5, 0))["teacher_pred"]
    assert hi > lo
