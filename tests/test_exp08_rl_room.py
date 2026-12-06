"""scripts/exp08_rl_room.py (EXP-08 sections 4 and 5): the fixed choice rule, and an end-to-end run with the map_32
checkpoints on training-seed buildings (never val, hyp or eval here)."""
from __future__ import annotations

import importlib
import json
import sys

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.core import repo_root


@pytest.fixture
def m8(monkeypatch):
    monkeypatch.syspath_prepend(str(repo_root() / "scripts"))
    for n in ("exp08_rl_room", "measure_headroom"):
        sys.modules.pop(n, None)
    yield importlib.import_module("exp08_rl_room")
    for n in ("exp08_rl_room", "measure_headroom"):
        sys.modules.pop(n, None)


def rows_for(m8, spec, eff, vs_base, ret=1.0):
    return [{"policy": spec, "level": lv, "return_rate": ret, "eff_coverage_mean": eff,
             "diff_vs_base_mean": vs_base, "diff_vs_gainlos_mean": vs_base} for lv in m8.LEVELS]


def test_section5_rule(m8):
    runs = ("a",)
    m8_pcts = m8.PCTS
    assert m8_pcts == (25, 50, 100) and m8.BASE_CHOICE_VALUE == 0.89519
    rows = (rows_for(m8, "ppo:a:25", 0.90, 0.012) + rows_for(m8, "ppo:a:50", 0.91, 0.009)
            + rows_for(m8, "ppo:a:100", 0.905, 0.02))
    res = m8.judge(rows, runs)
    assert res["candidates"] == ["ppo:a:25", "ppo:a:100"] and res["judged"] == "ppo:a:100"  # 50 %: tight < +1.0 %p
    assert res["reading"] == "강화학습 단계가 보탰다" and res["complete"]
    # a return below 1.00 excludes; a value at or below 0.89519 excludes
    rows2 = (rows_for(m8, "ppo:a:25", 0.95, 0.05, ret=0.98) + rows_for(m8, "ppo:a:50", 0.89519, 0.05)
             + rows_for(m8, "ppo:a:100", 0.80, 0.05))
    res2 = m8.judge(rows2, runs)
    assert res2["candidates"] == [] and res2["judged"] == m8.BASE
    assert res2["reading"].startswith("강화학습 단계에 여지를 줘도")
    # ties on the choice value go to the higher tight mean; unmeasured checkpoints are listed
    rows3 = rows_for(m8, "ppo:a:25", 0.92, 0.011) + rows_for(m8, "ppo:a:50", 0.92, 0.03)
    res3 = m8.judge(rows3, runs)
    assert res3["judged"] == "ppo:a:50" and res3["unmeasured"] == ["ppo:a:100"] and not res3["complete"]


@pytest.mark.slow
def test_end_to_end_with_map32_on_training_seeds(m8, monkeypatch, tmp_path):
    root = c.OUTPUT_ROOT
    if not (root / "checkpoints" / "map_32" / "ckpt_p025.zip").exists():
        pytest.skip("map_32 checkpoints not in this checkout")
    monkeypatch.setattr(c, "checkpoint_path", lambda run, pct: root / "checkpoints" / run / f"ckpt_p{pct:03d}.zip")
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setitem(c.SEED_SETS, "val", (100, 101))  # training seeds stand in for val
    monkeypatch.setattr(m8, "PCTS", (0, 25))  # 0 % against itself: nothing changes
    for lv in m8.LEVELS:
        ev.evaluate("gainlos", "stage4", "val", lv)
    assert m8.main(["--runs", "map_32", "--evaluate", "--summary", "--workers", "1"]) == 0
    same = json.loads(m8.choices_path("ppo:map_32:0", "L0.25").read_text())
    assert same["changed_vs_base_rate"] == 0.0 and same["decisions"] > 0
    other = json.loads(m8.choices_path("ppo:map_32:25", "L0.25").read_text())
    assert 0.0 <= other["changed_vs_base_rate"] <= 1.0 and 0.0 <= other["slot0_rate"] <= 1.0
    meta = json.loads((c.exp_dir(m8.EXP) / "meta_rl_room.json").read_text())
    res = meta["result"]
    assert set(res["checkpoints"]) == {"ppo:map_32:0", "ppo:map_32:25"} and res["complete"]
    assert res["checkpoints"]["ppo:map_32:0"]["tight_mean_vs_base"] == 0.0
    # records are ordinary evaluation records (deterministic policy)
    again = ev.run_batch("ppo:map_32:25", "stage4", "val", "L0.25")
    assert [r.actions for r in again] == [r.actions for r in ev.load_records(m8.name("ppo:map_32:25", "L0.25"))]
