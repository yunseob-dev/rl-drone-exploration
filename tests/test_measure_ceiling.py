"""scripts/measure_ceiling.py (EXP-04 check 1), on stand-in buildings (pre -> training seeds, hand-made buildings)."""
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
def mc(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "_stage_building", fake_stage_building)
    monkeypatch.setitem(c.SEED_SETS, "pre", SEEDS)
    monkeypatch.setattr(c, "METHODS", tuple(c.METHODS) + ("oracle_cand8", "oracle_cand16"))
    monkeypatch.setattr(c, "run_meta", lambda **extra: {"commit": "abc1234", "dirty": False, **extra})
    monkeypatch.syspath_prepend(str(repo_root() / "scripts"))
    for name in ("measure_ceiling", "measure_headroom"):
        sys.modules.pop(name, None)
    mod = importlib.import_module("measure_ceiling")
    for fam in mod.FAMILIES:
        for level in mod.LEVELS:
            for ref in mod.REFS:
                ev.evaluate(ref, fam, "pre", f"L{level:g}")
    yield mod
    for name in ("measure_ceiling", "measure_headroom"):
        sys.modules.pop(name, None)


def test_ceiling_rows_records_and_paired_differences(mc):
    rows = mc.run("oracle_cand8", 2)
    assert [(r["family"], r["level"]) for r in rows] == [(f, l) for f in mc.FAMILIES for l in mc.LEVELS]
    out = c.exp_dir(mc.EXP)
    with (out / "ceiling.csv").open() as fh:
        table = list(csv.DictReader(fh))
    assert list(table[0]) == list(mc.COLUMNS) and len(table) == 6
    r = rows[1]  # stage4 L0.25
    mine = ev.load_records(c.record_name("oracle_cand8", None, "stage4", "pre", "L0.25"))
    ref = {x.seed: x.eff_coverage for x in ev.load_records(c.record_name("gainlos", None, "stage4", "pre", "L0.25"))}
    d = [x.eff_coverage - ref[x.seed] for x in mine]
    assert r["vs_gainlos_mean_diff"] == pytest.approx(sum(d) / len(d))
    assert r["vs_gainlos_win"] + r["vs_gainlos_loss"] + r["vs_gainlos_tie"] == len(SEEDS)
    assert r["vs_gainlos_ci_low"] <= r["vs_gainlos_mean_diff"] <= r["vs_gainlos_ci_high"]
    assert r["return_rate"] == 1.0 and r["n"] == len(SEEDS)
    meta = json.loads((out / "meta_ceiling_oracle_cand8.json").read_text())
    assert meta["dirty"] is False and meta["method"] == "oracle_cand8"
    emeta = json.loads((c.eval_records_path(c.record_name("oracle_cand8", None, "stage2", "pre", "L0.125")).parent
                        / "meta.json").read_text())
    assert emeta["policy"] == "oracle_cand8" and emeta["experiment"] == mc.EXP
    # a second method is merged in, not overwritten
    mc.main(["--methods", "oracle_cand16", "--workers", "1"])
    with (out / "ceiling.csv").open() as fh:
        assert len(list(csv.DictReader(fh))) == 12
