"""Choreography pack: everything that is fixed per choreography, in one folder.

    pack.json            manifest (see docs/PACK_FORMAT.md)
    music_envelope.npy   z-normalised onset envelope of the reference track (the music itself is not stored)
    template.npz         Tf (C,4,8,3), Tm (C,4,8): choreography template for count alignment
    rules.json           compiled, audited and exemplar-calibrated rule instances
    exemplar_pose.npz    pose track of the demonstration recording (t, k2d, k3d, score, bbox)
    exemplar_counts.json the demonstration's count windows (same clock as exemplar_pose.npz)
    drs.json             (optional) learned score calibration
    exemplar.mp4         (optional) demonstration video for side-by-side clips; a skeleton is drawn when absent
"""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from .stl import GateConfig


class Pack:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        mf = self.root / "pack.json"
        if not mf.exists():
            raise FileNotFoundError(f"{mf} not found: a choreography pack needs a pack.json manifest")
        self.meta = json.loads(mf.read_text(encoding="utf-8"))
        m = self.meta
        self.name = m.get("name", self.root.name)
        self.title = m.get("title", self.name)
        mu = m["music"]
        self.sr, self.hop = int(mu.get("sr", 22050)), int(mu.get("hop", 256))
        self.period = float(mu["beat_period"])
        self.routine_start_ref = float(mu["routine_start_ref"])
        self.min_corr = float(mu.get("min_corr", 0.3))
        st = m["structure"]
        self.n_units = int(st["n_units"]); self.per_unit = int(st.get("counts_per_unit", 8))
        self.unit_name = st.get("unit_name", {"zh": "八拍", "en": "eight-count"})
        self.n_counts = self.n_units * self.per_unit
        al = m.get("alignment", {})
        self.max_lag, self.lam, self.step = float(al.get("max_lag", 0.8)), float(al.get("lam", 0.25)), float(al.get("step", 1 / 15))
        g = m.get("gate", {})
        self.gate = GateConfig(enabled=bool(g.get("enabled", True)), ratio=float(g.get("ratio", 0.55)), vis=float(g.get("vis", 0.5)))
        self.hybrid = bool(m.get("hybrid_2d", False))
        sc = m.get("scoring", {})
        self.weights = sc.get("weights", dict(rule=0.5, rhythm=0.25, form=0.25))
        self.rule_temperature = float(sc.get("rule_temperature", 0.5))
        self.document = m.get("document", {})

    def path(self, key, default=None):
        rel = self.meta.get("files", {}).get(key, default)
        return None if rel is None else self.root / rel

    @cached_property
    def ref_envelope(self) -> np.ndarray:
        return np.load(self.path("music_envelope", "music_envelope.npy")).astype(np.float32)

    @cached_property
    def template(self):
        d = np.load(self.path("template", "template.npz"))
        return d["Tf"], d["Tm"]

    @cached_property
    def rules(self) -> list[dict]:
        return json.loads(self.path("rules", "rules.json").read_text(encoding="utf-8"))["instances"]

    @cached_property
    def exemplar_pose(self):
        p = self.path("exemplar_pose", "exemplar_pose.npz")
        return dict(np.load(p)) if p and p.exists() else None

    @cached_property
    def exemplar_counts(self):
        p = self.path("exemplar_counts", "exemplar_counts.json")
        return json.loads(p.read_text()) if p and p.exists() else None

    @property
    def exemplar_video(self):
        p = self.path("exemplar_video")
        return p if p and p.exists() else None

    @cached_property
    def drs(self):
        p = self.path("drs", "drs.json")
        return json.loads(p.read_text()) if p and p.exists() else None

    def check(self) -> list[str]:
        """Consistency checks; returns a list of problems (empty = ok)."""
        from .predicates import validate_rules
        errs = []
        Tf, Tm = self.template
        if Tf.shape[0] != self.n_counts:
            errs.append(f"template has {Tf.shape[0]} counts, structure says {self.n_counts}")
        names = {f"{c // self.per_unit + 1}-{c % self.per_unit + 1}" for c in range(self.n_counts)}
        errs += [f"rule {r['rule_id']} refers to unknown count {r['count']}" for r in self.rules if r["count"] not in names]
        errs += validate_rules(self.rules)
        if self.exemplar_pose is not None and self.exemplar_counts is not None and len(self.exemplar_counts) != self.n_counts:
            errs.append("exemplar_counts length does not match the structure")
        return errs
