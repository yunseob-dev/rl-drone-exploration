"""scripts/measure_stage0.py (EXP-05 stage 0), on stand-in buildings (pre -> training seeds, hand-made buildings)."""
from __future__ import annotations

import csv
import importlib
import json
import sys

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.core import repo_root

SMALL = c.parse_building([["S...", ".#..", "....", "..#."], ["....", "....", ".##.", "...."]])
SEEDS = (100, 101, 102, 103)


def fake_stage_building(k, seed):
    base = c.fixture_building() if seed % 2 == 0 else SMALL
    return c.finish_building(base.grid, base.start, seed, {"stage": k})


@pytest.fixture
def m0(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "_stage_building", fake_stage_building)
    monkeypatch.setitem(c.SEED_SETS, "pre", SEEDS)
    monkeypatch.setattr(c, "run_meta", lambda **extra: {"commit": "abc1234", "dirty": False, **extra})
    monkeypatch.syspath_prepend(str(repo_root() / "scripts"))
    names = ("measure_stage0", "measure_ceiling", "measure_headroom")
    for name in names:
        sys.modules.pop(name, None)
    mod = importlib.import_module("measure_stage0")
    for fam in mod.FAMILIES:
        for level in mod.LEVELS:
            ev.evaluate("gainlos", fam, "pre", f"L{level:g}")
    yield mod
    for name in names:
        sys.modules.pop(name, None)


def test_stage0_rows_choice_and_decisions(m0):
    choice = m0.run(2)
    out = c.exp_dir(m0.EXP)
    with (out / "stage0.csv").open() as fh:
        table = list(csv.DictReader(fh))
    assert list(table[0]) == list(m0.COLUMNS) and len(table) == 12
    assert all(float(r["return_rate"]) == 1.0 for r in table)
    eff = {(r["rule"], r["family"], r["level"]): float(r["eff_coverage_mean"]) for r in table}
    mean = {rule: sum(eff[(rule, "stage4", str(lv))] for lv in m0.LEVELS) / 3 for rule in m0.RULES}
    want = "B" if mean["hl_first_b"] >= mean["hl_first_a"] + 0.005 else "A"
    assert choice["rule"] == want and json.loads((out / "stage0_choice.json").read_text())["rule"] == want
    dec = {(r["rule"], r["family"], r["level"]): float(r["decisions_mean"]) for r in table}
    assert all(dec[("hl_first_b", f, str(lv))] >= dec[("hl_first_a", f, str(lv))]
               for f in m0.FAMILIES for lv in m0.LEVELS)
    recs = ev.load_records(c.record_name("hl_first_a", None, "stage4", "pre", "L0.25"))
    assert [r.seed for r in recs] == list(SEEDS)
    meta = json.loads((c.eval_records_path(c.record_name("hl_first_b", None, "stage2", "pre", "L0.375")).parent
                       / "meta.json").read_text())
    assert len(meta["decisions"]) == len(SEEDS) and meta["dirty"] is False

