"""scripts/measure_headroom.py (EXP-02) and evaluate.run_batch, on stand-in buildings.

The `pre` seed set is replaced by a few training-range seeds and every stage building by one of two hand-made
buildings, so nothing here rolls a real `pre` building (the generator is fixed only at gate 1).
"""
from __future__ import annotations

import csv
import dataclasses
import importlib.util
import json
import math
import statistics
import sys

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.core import repo_root

SMALL = c.parse_building([["S...", ".#..", "....", "..#."], ["....", "....", ".##.", "...."]])
SEEDS = (100, 101, 102, 103, 104)


def fake_stage_building(k, seed):
    base = c.fixture_building() if seed % 2 == 0 else SMALL
    return c.finish_building(base.grid, base.start, seed, {"stage": k})


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "_stage_building", fake_stage_building)
    monkeypatch.setitem(c.SEED_SETS, "pre", SEEDS)


@pytest.fixture
def mh():
    spec = importlib.util.spec_from_file_location("measure_headroom", repo_root() / "scripts" / "measure_headroom.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["measure_headroom"] = mod  # worker processes pickle its functions by module name
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("measure_headroom", None)


def read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def strip(records):
    return [dataclasses.replace(r, decide_ms=0.0) for r in records]


@pytest.mark.parametrize("method,reps", [("random", 3), ("gain", 1), ("oracle", 1)])
def test_run_batch_with_workers_equals_one_process(method, reps):
    one = ev.run_batch(method, "stage4", "pre", "L0.5", reps=reps)
    four = ev.run_batch(method, "stage4", "pre", "L0.5", reps=reps, workers=4)
    assert strip(one) == strip(four)
    assert [(r.seed, r.rep) for r in four] == [(s, k) for s in SEEDS for k in range(reps)]


def test_run_batch_rejects_bad_workers():
    with pytest.raises(ValueError):
        ev.run_batch("nearest", "stage4", "pre", "L0.5", workers=0)


def test_c_battery_rows_follow_the_definition(mh):
    stats = mh.run_c_battery("stage4", 2, None)
    rows = read(c.exp_dir(mh.EXP) / "c_battery.csv")
    assert list(rows[0]) == ["seed", "n_reachable", "floor_cells", "t95", "dist_home_t95", "ratio"]
    assert [int(r["seed"]) for r in rows] == list(SEEDS)
    for r in rows:
        t, dh, fc = int(r["t95"]), int(r["dist_home_t95"]), int(r["floor_cells"])
        assert float(r["ratio"]) == pytest.approx((t + dh) / fc)
    direct = mh.c_battery_row((4, 101, None))
    assert int(rows[1]["t95"]) == direct["t95"] and direct["success"]
    ratios = sorted(float(r["ratio"]) for r in rows)
    assert stats["median"] == pytest.approx(statistics.median(ratios)) and stats["n_not_reached"] == 0
    meta = json.loads((c.exp_dir(mh.EXP) / "meta_c-battery.json").read_text())
    assert meta["step"] == "c-battery" and meta["result"]["n"] == len(SEEDS)


def test_levels_write_summaries_records_and_headroom(mh):
    heads = mh.run_levels("stage4", 2, None, (0.5, 1.0), mh.METHODS)
    out = c.exp_dir(mh.EXP)
    levels = read(out / "levels.csv")
    assert list(levels[0]) == ["family", "level", "method", *c.SUMMARY_KEYS]
    assert len(levels) == 2 * len(mh.METHODS)
    assert all(float(r["return_rate"]) == 1.0 for r in levels)
    rand = ev.load_records(c.record_name("random", None, "stage4", "pre", "L0.5"))
    assert len(rand) == mh.RANDOM_REPS * len(SEEDS)
    head = read(out / "headroom.csv")
    assert [h["level"] for h in head] == ["0.5", "1.0"]
    # recompute the headroom of level 1.0 from the saved records
    h = heads[1]
    by = {m: ev.load_records(c.record_name(m, None, "stage4", "pre", "L1")) for m in mh.RULES + ("oracle",)}
    means = {m: sum(r.eff_coverage for r in by[m]) / len(by[m]) for m in mh.RULES}
    assert h["strongest_rule"] == max(mh.RULES, key=lambda m: (means[m], -mh.RULES.index(m)))
    rule = {r.seed: r.eff_coverage for r in by[h["strongest_rule"]]}
    diffs = [r.eff_coverage - rule[r.seed] for r in by["oracle"]]
    mean = sum(diffs) / len(diffs)
    half = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    assert (h["mean_diff"], h["ci_low"], h["ci_high"], h["n"]) == pytest.approx((mean, mean - half, mean + half, 5))
    assert float(head[1]["mean_diff"]) == pytest.approx(mean)
    # a second family is merged in, not overwritten
    mh.run_levels("stage2", 1, None, (0.5,), ("nearest",))
    levels = read(out / "levels.csv")
    assert len(levels) == 2 * len(mh.METHODS) + 1 and len(read(out / "headroom.csv")) == 2
    meta = json.loads((ev.c.eval_records_path(c.record_name("random", None, "stage4", "pre", "L0.5")).parent
                       / "meta.json").read_text())
    assert meta["reps"] == mh.RANDOM_REPS and meta["workers"] == 2


def test_levels_with_another_radius_go_to_r_files(mh):
    mh.run_levels("stage4", 1, 4, (1.0,), mh.METHODS)
    out = c.exp_dir(mh.EXP)
    assert (out / "levels_r4.csv").exists() and (out / "headroom_r4.csv").exists()
    assert not (out / "levels.csv").exists()
    assert c.eval_records_path(c.record_name("gainlos", None, "stage4", "pre", "L1", sensor_radius=4)).exists()


def test_stages_measure_low_middle_high(mh):
    assert mh.stage_levels(1) == (1.5,)
    assert mh.stage_levels(2) == (0.5, 1.0, 1.5)
    assert mh.stage_levels(3) == (1.0, 1.25, 1.5)
    rows = mh.run_stages(2)
    assert [(r["stage"], r["level"]) for r in rows] == [(1, 1.5), (2, 0.5), (2, 1.0), (2, 1.5),
                                                        (3, 1.0), (3, 1.25), (3, 1.5)]
    assert len(read(c.exp_dir(mh.EXP) / "stage_nearest.csv")) == 7 and all(r["n"] == len(SEEDS) for r in rows)


def test_command_line_prints_each_step(mh, capsys):
    assert mh.main(["c-battery", "--workers", "1"]) == 0
    assert mh.main(["levels", "--workers", "1", "--levels", "1.0"]) == 0
    assert mh.main(["stages", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "C_BATTERY (stage4, pre, n 5): median" in out
    assert "stage4 L1: nearest" in out and "strongest" in out and "oracle below rule on" in out
    assert out.count("stage ") >= 7


def test_one_meta_per_step_and_stages_reuse_levels_records(mh, monkeypatch, capsys):
    calls = []

    def fake_meta(**extra):
        calls.append(1)
        return {"commit": "abc", "dirty": False, **extra}

    monkeypatch.setattr(c, "run_meta", fake_meta)
    mh.run_levels("stage2", 2, None, (0.5,), ("nearest",))
    assert len(calls) == 1  # taken once, before anything is written
    name = c.record_name("nearest", None, "stage2", "pre", "L0.5")
    meta = json.loads((c.eval_records_path(name).parent / "meta.json").read_text())
    assert meta["commit"] == "abc" and meta["dirty"] is False and meta["c_battery"] == c.C_BATTERY
    before = c.eval_records_path(name).read_text()
    capsys.readouterr()
    rows = mh.run_stages(1)
    assert f"reusing {name}" in capsys.readouterr().out
    assert c.eval_records_path(name).read_text() == before  # not rolled again, not rewritten
    assert len(calls) == 2
    assert rows[1]["eff_coverage_mean"] == ev.summarize(ev.load_records(name))["eff_coverage_mean"]
    step = json.loads((c.exp_dir(mh.EXP) / "meta_stages.json").read_text())
    assert step["step"] == "stages" and step["commit"] == "abc"


@pytest.mark.slow
def test_learned_policies_use_spawn_workers_and_match_one_process(monkeypatch):
    """A real checkpoint (tracked in outputs/) on real stage-2 buildings of training seeds: spawn workers give the
    same records as one process, also after the parent itself has loaded torch (the fork hang)."""
    ckpt = c.checkpoint_path("ppo_probe_bat_16", 100)
    real_root = repo_root() / "outputs"
    if not (real_root / ckpt.relative_to(c.OUTPUT_ROOT)).exists():
        pytest.skip("checkpoint not in this checkout")
    monkeypatch.setattr(c, "OUTPUT_ROOT", real_root)  # read the checkpoint; nothing is written
    from drone_rl import building

    monkeypatch.setattr(ev, "_stage_building", building.stage_building)
    monkeypatch.setitem(c.SEED_SETS, "pre", (100, 101, 102))
    spec = "ppo:ppo_probe_bat_16:100"
    one = ev.run_batch(spec, "stage2", "pre", "L0.5")  # loads torch in this process first
    two = ev.run_batch(spec, "stage2", "pre", "L0.5", workers=2)
    assert strip(one) == strip(two)
