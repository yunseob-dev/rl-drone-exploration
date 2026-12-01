"""scripts/eval_policy.py and scripts/eval_summary.py (dev2), on the stand-ins of test_evaluate.py."""
from __future__ import annotations

import importlib.util

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.fake_env import FakeEnv



def load(name):
    from drone_rl.core import repo_root

    spec = importlib.util.spec_from_file_location(name, repo_root() / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch, tmp_path):
    fixture = c.fixture_building()
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "_stage_building", lambda k, seed: c.finish_building(fixture.grid, fixture.start, seed))
    monkeypatch.setattr(ev, "_make_env", lambda shield, sensor_radius: FakeEnv(shield=shield))
    monkeypatch.setitem(c.SEED_SETS, "val", c.VAL_SEEDS[:10])  # 10 of 50: keeps the run short
    monkeypatch.setitem(c.SEED_SETS, "pre", c.PRE_SEEDS[:10])


def test_eval_policy_saves_records_and_prints_a_summary(capsys):
    assert load("eval_policy").main(["--policy", "nearest", "--family", "stage2", "--seeds", "val",
                                     "--battery", "L0.5"]) == 0
    out = capsys.readouterr().out
    assert "nearest_stage2_val_L0500" in out and "return_rate 1.000" in out
    assert len(ev.load_records("nearest_stage2_val_L0500")) == len(c.SEED_SETS["val"])


def test_eval_policy_reps_and_name(capsys):
    load("eval_policy").main(["--policy", "random", "--family", "stage2", "--seeds", "pre", "--battery", "B20",
                              "--reps", "2", "--name", "rand_pre"])
    assert len(ev.load_records("rand_pre")) == 2 * len(c.SEED_SETS["pre"])


def test_eval_summary_prints_one_row_per_name(capsys):
    ev.evaluate("nearest", "stage2", "val", "L0.5")
    ev.evaluate("gain", "stage2", "val", "L0.5")
    capsys.readouterr()
    load("eval_summary").main(["nearest_stage2_val_L0500", "gain_stage2_val_L0500"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("name")
    assert lines[1].startswith("nearest_stage2_val_L0500") and " 10 " in lines[1]
