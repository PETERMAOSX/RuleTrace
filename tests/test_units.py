import numpy as np

from ruletrace import audio, grounding, stl
from ruletrace.compiler.expand import apply_corrections, expand, mirror_pred
from ruletrace.predicates import fmt, validate


def test_xcorr_recovers_offset():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(3000)
    x = np.concatenate([rng.standard_normal(137), ref])[:3000]
    lag, r, _ = audio.xcorr_offset(ref, x)
    assert lag == 137 and r > 0.99


def test_fit_beat_grid_with_outliers():
    b = 0.3 + 0.4346 * np.arange(60); b[[5, 17]] += 0.15
    phase, period = audio.fit_beat_grid(b)
    assert abs(period - 0.4346) < 1e-4 and abs(phase - 0.3) < 1e-3


def test_viterbi_tracks_smooth_lag():
    deltas = np.arange(-0.8, 0.81, 1 / 15)
    true = np.r_[np.zeros(20), np.full(20, 0.2)]
    C = (deltas[None] - true[:, None]) ** 2 + 0.01 * np.random.default_rng(1).random((40, len(deltas)))
    path = grounding.viterbi(C, deltas, lam=0.1)
    assert np.abs(deltas[path] - true).max() < 0.07


def _signals(elev_deg, n=30):
    """Frontal stick figure whose arms are at the given elevation (deg) in every frame."""
    a = np.radians(elev_deg)
    P = np.zeros((n, 17, 3)); S = np.full((n, 17), 0.9)
    base = {5: (0.2, 1.42), 6: (-0.2, 1.42), 11: (0.12, 0.92), 12: (-0.12, 0.92), 13: (0.13, 0.5), 14: (-0.13, 0.5),
            15: (0.14, 0.08), 16: (-0.14, 0.08), 0: (0, 1.65), 3: (-0.08, 1.64), 4: (0.08, 1.64)}
    for k, (x, y) in base.items():
        P[:, k, :2] = (x, y)
    P[:, 9, :2] = P[:, 5, :2] + 0.6 * np.array([np.cos(a), np.sin(a)]); P[:, 7, :2] = (P[:, 5, :2] + P[:, 9, :2]) / 2
    P[:, 10, :2] = P[:, 6, :2] + 0.6 * np.array([-np.cos(a), np.sin(a)]); P[:, 8, :2] = (P[:, 6, :2] + P[:, 10, :2]) / 2
    return dict(P=P, score=S, t=np.arange(n) / 15.0)


def _count():
    return [dict(count="1-1", start=0.0, end=2.0, beat_time=1.0, status="ok")]


def test_stl_verdicts_and_robustness():
    sg = stl.Signals(_signals(45))
    up = dict(rule_id="r", count="1-1", temporal="F", predicates=[dict(signal="elev", args=["L_arm"], op="approx", value=45, tol=15)])
    down = dict(up, predicates=[dict(signal="elev", args=["L_arm"], op="approx", value=-45, tol=15)])
    e1, e2 = stl.evaluate(sg, [up, down], _count())
    assert e1["verdict"] == "T" and abs(e1["rho"] - 1.0) < 1e-6          # 15 deg margin / 15 deg scale
    assert e2["verdict"] == "F" and abs(e2["measured"][0] - 45) < 0.5


def test_kleene_or_and_unknown():
    sig = _signals(45); sig["score"][:, 10] = 0.0                       # right wrist never observed
    sg = stl.Signals(sig, gate=stl.GateConfig(enabled=False))
    either = dict(rule_id="r", count="1-1", temporal="F", predicates=[{"any_of": [
        [dict(signal="elev", args=["R_arm"], op="approx", value=45, tol=15)],
        [dict(signal="elev", args=["L_arm"], op="approx", value=45, tol=15)]]}])
    only_right = dict(either, predicates=[dict(signal="elev", args=["R_arm"], op="approx", value=45, tol=15)])
    e1, e2 = stl.evaluate(sg, [either, only_right], _count())
    assert e1["verdict"] == "T"                 # a satisfied disjunct decides despite the unknown one
    assert e2["verdict"] == "?"


def test_gate_marks_side_view_unknown():
    sig = _signals(0, n=60); k2d = sig["P"][:, :, :2].copy()
    k2d[30:, 5, 0] = 0.01; k2d[30:, 6, 0] = -0.01                        # shoulders collapse = side-on in the image
    sg = stl.Signals(sig, k2d=k2d)
    r = dict(rule_id="r", count="1-1", temporal="F", predicates=[dict(signal="elev", args=["L_arm"], op="approx", value=0, tol=15)])
    late = [dict(count="1-1", start=2.5, end=3.9, beat_time=3.2, status="ok")]
    assert stl.evaluate(sg, [r], late)[0]["why"] == "side_view"


def test_predicate_validation_and_rendering():
    assert validate(dict(signal="elev", args=["L_arm"], op="approx", value=90, tol=None)) == []
    assert validate(dict(signal="dist", args=["L_thigh", "R_thigh"], op="le", value=0.2))      # segments are not points
    assert fmt(dict(signal="joint", args=["L_elbow"], op="approx", value=90, tol=15)) == "左肘内角≈90°±15"
    assert "angle(L_elbow)" in fmt(dict(signal="joint", args=["L_elbow"], op="approx", value=90, tol=15), lang="en")


def test_mirror_and_expand():
    assert mirror_pred(dict(signal="dist", args=["L_wrist", "waist_L"], op="le", value=0.35))["args"] == ["R_wrist", "waist_R"]
    items = [dict(section="1", eight=2, beats=[1, 3], part="arm", text="左臂上举", temporal="F",
                  predicates=[dict(signal="elev", args=["L_arm"], op="approx", value=90, tol=None)], visual="")]
    items, log = apply_corrections(items, {"0": dict(status="ok_note", reason="checked")})
    inst = expand(items, {"1": dict(pages="1-2", front=1, back=5)})
    assert [x["count"] for x in inst] == ["2-1", "2-3", "6-1", "6-3"]
    assert inst[2]["text"] == "右臂上举" and inst[2]["predicates"][0]["args"] == ["R_arm"]
    assert inst[0]["predicates"][0]["tol"] == 15.0 and log[0]["status"] == "ok_note"
