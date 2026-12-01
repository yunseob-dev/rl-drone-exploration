"""scripts/exp06_gain_pred.py (EXP-06 diagnosis): the map patch and the collected labels."""
from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl.core import repo_root


@pytest.fixture
def m6(monkeypatch):
    monkeypatch.syspath_prepend(str(repo_root() / "scripts"))
    for n in ("exp06_gain_pred", "measure_ceiling", "measure_headroom"):
        sys.modules.pop(n, None)
    yield importlib.import_module("exp06_gain_pred")
    for n in ("exp06_gain_pred", "measure_ceiling", "measure_headroom"):
        sys.modules.pop(n, None)


def test_collected_labels_are_the_oracle_gains(m6):
    m6.SAMPLE_P = 1.0
    idx, rows = m6.collect_one((0, 100, 0.25))  # a training seed
    assert idx == 0 and rows
    x, patches, gain, p, lg = rows[0]
    assert x.shape[1] == c.SEL_FEATS + c.VEC_DIM and patches.shape[1:] == (6, 13, 13)
    assert len(gain) == len(p) == len(lg) == len(x) <= c.SEL_K and (gain >= 0).all() and (p >= 1).all()
