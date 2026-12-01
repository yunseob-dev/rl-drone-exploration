"""Rule-based baselines and evaluate on the real environment and generator (dev2, task 2-3).

docs/dev/04-test-plan.md, "frontier.py" 2: stage-2 buildings from fixed training-range seeds x battery levels
0.25, 0.5, 1.0, every method must come back. 5 buildings by default, 20 under `slow`. Seeds are training-range
seeds only (never hyp / eval).
"""
from __future__ import annotations

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.building import stage_building
from drone_rl.env import DroneExploreEnv
from drone_rl.frontier import make_frontier_policy
from drone_rl.rollout import run_episode

METHODS = ("random", "nearest", "gain", "gainlos", "oracle")
LEVELS = (0.25, 0.5, 1.0)


def come_back(method, seeds):
    env = DroneExploreEnv()
    for seed in seeds:
        b = stage_building(2, seed)
        for level in LEVELS:
            trace = run_episode(env, make_frontier_policy(method, seed), b, c.battery_for(b, level))
            assert trace.success, (method, seed, level, trace.fail_reason)
            if method != "oracle":  # oracle's H is the true-map distance; the known-map one may be longer
                assert min(bt - h for bt, h in zip(trace.battery, trace.dist_home)) >= 0


@pytest.mark.parametrize("method", METHODS)
def test_every_method_comes_back_on_stage2(method):
    come_back(method, range(100, 105))


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_every_method_comes_back_on_20_stage2_buildings(method):
    come_back(method, range(100, 120))


def test_evaluate_on_the_real_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setitem(c.SEED_SETS, "pre", (100, 101, 102))  # training-range stand-in for a real seed set
    records = ev.evaluate("gainlos", "stage2", "pre", "L0.5")
    assert [r.seed for r in records] == [100, 101, 102] and all(r.success for r in records)
    b = stage_building(2, 101)
    trace = run_episode(DroneExploreEnv(), make_frontier_policy("gainlos"), b, c.battery_for(b, 0.5))
    assert records[1].actions == trace.actions and records[1].coverage == trace.coverage[-1]
    assert (records[1].size, records[1].height, records[1].n_reachable) == (b.size, b.height, b.n_reachable)
    assert ev.parse_building_spec("stage2:101").n_reachable == b.n_reachable
    assert ev.load_records(c.record_name("gainlos", None, "stage2", "pre", "L0.5")) == records
