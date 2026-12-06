"""evaluate.py (dev2): docs/dev/04-test-plan.md, "evaluate.py", and invariant 18.

Before building.py and env.py are merged, the stage buildings and the environment are stand-ins: every
`stage<k>:<seed>` building is one of two hand-made buildings carrying that seed, and the environment is FakeEnv.
Only the `val` and `pre` seed sets are rolled (never `hyp` or `eval`).
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.fake_env import FakeEnv
from drone_rl.rollout import run_episode

SMALL = c.parse_building([["S...", ".#..", "....", "..#."], ["....", "....", ".##.", "...."]])


def fake_stage_building(k, seed):
    base = c.fixture_building() if seed % 2 == 0 else SMALL
    return c.finish_building(base.grid, base.start, seed, {"stage": k, "fake": True})


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "_stage_building", fake_stage_building)
    monkeypatch.setattr(ev, "_make_env", lambda shield, sensor_radius: FakeEnv(shield=shield))
    monkeypatch.setitem(c.SEED_SETS, "pre", tuple(range(4_000_000, 4_000_010)))  # 10 of 200: keeps the run short


def rec(seed, eff, *, success=True, family="stage4", level=0.25, radius=c.SENSOR_RADIUS, rep=0, **kw):
    base = dict(method="nearest", run="nearest", pct=None, family=family, seed=seed, size=32, height=6, level=level,
                battery0=100, rep=rep, sensor_radius=radius, success=success, fail_reason=None if success else
                c.FAIL_BATTERY_OUT, steps=50, coverage=eff, eff_coverage=eff if success else 0.0, battery_left=10,
                n_reachable=1000, floor_cells=300, home_dist_end=0, returning_at_end=None, neg_margin_step=None,
                mean_z=1.0, decide_ms=1.0, actions=[0, 1, c.A_LAND])
    base.update(kw)
    return c.EpisodeRecord(**base)


# --- 1. spec parsers

def test_parse_policy_spec_every_form():
    for m in ev.RULE_METHODS:
        assert ev.parse_policy_spec(m) == (m, None, None)
    assert ev.parse_policy_spec("ppo:ppo_curr_32:100") == ("ppo", "ppo_curr_32", 100)
    assert ev.parse_policy_spec("ppo+shield:ppo_curr_32:25") == ("ppo+shield", "ppo_curr_32", 25)
    for bad in ("", "greedy", "ppo", "ppo:run", "ppo:run:x", "ppo::100", "ppo:a:b:1", "shield:r:1", "Nearest"):
        with pytest.raises(ValueError):
            ev.parse_policy_spec(bad)


def test_make_policy_builds_rule_methods_and_rejects_bad_specs():
    for m in ("random", "nearest", "gain"):
        p = ev.make_policy(m)
        assert callable(p) and not getattr(p, "needs_truth", False)
    with pytest.raises(ValueError):
        ev.make_policy("greedy")


def test_parse_building_spec_every_form():
    assert ev.parse_building_spec("fixture").n_reachable == 217
    b = ev.parse_building_spec("stage2:123")
    assert b.seed == 123 and b.params["stage"] == 2
    for bad in ("", "stage", "stage2", "stage2:", "stage9:1", "stage2:-1", "stage2:x", "fixture:1", "rooms16:1"):
        with pytest.raises(ValueError):
            ev.parse_building_spec(bad)


def test_buildings_by_family_and_seed_set():
    got = ev.buildings("stage4", "val")
    assert [b.seed for b in got] == sorted(c.VAL_SEEDS)
    assert all(b.params["stage"] == 4 for b in got)
    for fam, ss in (("stage9", "val"), ("rooms", "val"), ("stage4", "test"), ("stage4:1", "val")):
        with pytest.raises(ValueError):
            ev.buildings(fam, ss)


def test_parse_battery_every_form():
    b = c.fixture_building()
    assert ev.parse_battery("L0.25", b) == (c.battery_for(b, 0.25), 0.25)
    assert ev.parse_battery("L1", b) == (c.battery_for(b, 1.0), 1.0)
    assert ev.parse_battery("L.5", b) == (c.battery_for(b, 0.5), 0.5)
    assert ev.parse_battery("B120", b) == (120, None)
    assert ev.parse_battery("B0", b) == (0, None)
    for bad in ("", "L", "L0", "L-1", "Lx", "B", "B-3", "B1.5", "120", "l0.25"):
        with pytest.raises(ValueError):
            ev.parse_battery(bad, b)


# --- 2. evaluate

def test_evaluate_one_row_per_seed_matching_the_trace():
    records = ev.evaluate("nearest", "stage2", "val", "L0.5")
    assert len(records) == len(c.VAL_SEEDS)
    assert [r.seed for r in records] == sorted(c.VAL_SEEDS)
    r = records[1]
    b = fake_stage_building(2, r.seed)
    trace = run_episode(FakeEnv(), ev.make_policy("nearest"), b, c.battery_for(b, 0.5))
    assert (r.method, r.run, r.pct, r.family, r.level, r.rep, r.sensor_radius) == \
        ("nearest", "nearest", None, "stage2", 0.5, 0, c.SENSOR_RADIUS)
    assert (r.size, r.height, r.n_reachable, r.floor_cells) == (b.size, b.height, b.n_reachable, b.floor_cells)
    assert r.actions == trace.actions and r.steps == len(trace.cells) - 1
    assert r.success and r.fail_reason is None and r.returning_at_end is None
    assert r.coverage == trace.coverage[-1] == r.eff_coverage
    assert r.battery0 == trace.battery0 and r.battery_left == trace.battery[-1]
    assert r.home_dist_end == 0 and r.neg_margin_step is None
    assert r.mean_z == pytest.approx(np.mean([cell[0] for cell in trace.cells]))


def test_evaluate_saves_under_record_name():
    records = ev.evaluate("gain", "stage4", "pre", "B30")
    name = c.record_name("gain", None, "stage4", "pre", "B30")
    assert name == "gain_stage4_pre_B30"
    assert c.eval_records_path(name).exists()
    assert ev.load_records(name) == records
    assert all(r.level is None and r.battery0 == 30 for r in records)
    meta = json.loads((c.eval_records_path(name).parent / "meta.json").read_text())
    assert (meta["policy"], meta["family"], meta["seedset"], meta["battery"], meta["reps"], meta["sensor_radius"]) \
        == ("gain", "stage4", "pre", "B30", 1, c.SENSOR_RADIUS)
    assert {"commit", "dirty", "machine"} <= set(meta)


def test_evaluate_random_reps_use_seed_times_1000_plus_rep():
    records = ev.evaluate("random", "stage2", "val", "L1.0", reps=3, name="rand_check")
    assert len(records) == 3 * len(c.VAL_SEEDS)
    assert [(r.seed, r.rep) for r in records[:4]] == [(2_000_000, 0), (2_000_000, 1), (2_000_000, 2), (2_000_001, 0)]
    for r in records[:6]:
        b = fake_stage_building(2, r.seed)
        trace = run_episode(FakeEnv(), ev.make_policy("random", seed=r.seed * 1000 + r.rep), b, r.battery0)
        assert r.actions == trace.actions
    assert records[0].actions != records[1].actions or records[1].actions != records[2].actions
    assert all(r.success for r in records)
    assert c.eval_records_path("rand_check").exists()


def test_evaluate_rejects_bad_reps():
    with pytest.raises(ValueError):
        ev.evaluate("nearest", "stage2", "val", "L0.5", reps=0)


def test_record_fields_of_a_failed_episode():
    b = c.fixture_building()
    away = (3, 1, 4, 0, 2, 5)  # x + 1 first: runs along row 0 and never turns back
    trace = run_episode(FakeEnv(), lambda obs, mask, s: next(d for d in away if mask[d]), b, 8)
    assert not trace.success
    r = ev.to_record(trace, method="nearest", run="nearest", pct=None, family="stage2", level=None, rep=0,
                     sensor_radius=4)
    assert r.fail_reason == c.FAIL_BATTERY_OUT and r.eff_coverage == 0.0 and r.coverage > 0
    h = trace.dist_home
    assert r.returning_at_end == (h[-1] < h[max(0, len(h) - 6)])
    margins = [bt - d for bt, d in zip(trace.battery, h)]
    assert r.neg_margin_step == next(t for t, m in enumerate(margins) if m < 0)
    assert r.sensor_radius == 4 and r.battery_left == 0


def test_record_names_differ_with_every_part():
    names = {
        c.record_name("nearest", None, "stage4", "hyp", "L0.25"),
        c.record_name("gain", None, "stage4", "hyp", "L0.25"),
        c.record_name("ppo", "ppo_a_32", "stage4", "hyp", "L0.25", pct=100),
        c.record_name("ppo", "ppo_b_32", "stage4", "hyp", "L0.25", pct=100),
        c.record_name("ppo", "ppo_a_32", "stage4", "hyp", "L0.25", pct=50),
        c.record_name("ppo+shield", "ppo_a_32", "stage4", "hyp", "L0.25", pct=100),
        c.record_name("nearest", None, "stage3", "hyp", "L0.25"),
        c.record_name("nearest", None, "stage4", "val", "L0.25"),
        c.record_name("nearest", None, "stage4", "hyp", "L0.5"),
        c.record_name("nearest", None, "stage4", "hyp", "B120"),
        c.record_name("nearest", None, "stage4", "hyp", "L0.25", sensor_radius=4),
    }
    assert len(names) == 11


# --- 3. save / load

def test_save_load_round_trip_with_none_and_bools():
    records = [rec(1, 0.4), rec(2, 0.3, success=False, returning_at_end=True, neg_margin_step=7, level=None,
                               coverage=0.123456789012345)]
    path = ev.save_records(records, "roundtrip")
    assert path == c.eval_records_path("roundtrip")
    assert ev.load_records("roundtrip") == records


# --- 4. summarize

def test_summarize_by_hand():
    records = [
        rec(1, 0.5, steps=10, battery_left=4),
        rec(2, 0.7, steps=20, battery_left=2),
        rec(3, 0.6, success=False, coverage=0.6, steps=30, returning_at_end=True),
        rec(4, 0.2, success=False, coverage=0.2, steps=40, returning_at_end=False),
    ]
    s = ev.summarize(records)
    assert tuple(s) == c.SUMMARY_KEYS
    assert (s["n"], s["n_success"], s["return_rate"]) == (4, 2, 0.5)
    assert s["eff_coverage_mean"] == pytest.approx((0.5 + 0.7) / 4)
    assert s["coverage_mean"] == pytest.approx((0.5 + 0.7 + 0.6 + 0.2) / 4)
    assert s["coverage_success_mean"] == pytest.approx(0.6)
    assert s["steps_median"] == 25.0 and s["battery_left_median"] == 3.0
    assert (s["fail_returning"], s["fail_exploring"]) == (1, 1)
    # Wilson 95% for 2 / 4
    assert s["return_ci_low"] == pytest.approx(0.1500, abs=1e-4)
    assert s["return_ci_high"] == pytest.approx(0.8500, abs=1e-4)


def test_summarize_without_successes():
    s = ev.summarize([rec(1, 0.3, success=False, returning_at_end=False)])
    assert s["return_rate"] == 0.0 and s["return_ci_low"] == 0.0
    assert s["return_ci_high"] == pytest.approx(0.7935, abs=1e-4)
    assert s["coverage_success_mean"] is None and s["battery_left_median"] is None
    s = ev.summarize([rec(1, 0.3)])
    assert s["return_ci_high"] == 1.0 and s["return_ci_low"] == pytest.approx(0.2065, abs=1e-4)


# --- 5. sign test

def test_sign_test_known_values():
    assert ev.sign_test_p(8, 2) == pytest.approx(0.109375)
    assert ev.sign_test_p(2, 8) == pytest.approx(0.109375)
    assert ev.sign_test_p(0, 0) == 1.0
    assert ev.sign_test_p(5, 5) == 1.0
    assert ev.sign_test_p(10, 0) == pytest.approx(2 / 1024)
    assert ev.sign_test_p(15, 5) == pytest.approx(0.04138947, abs=1e-8)


# --- 6. paired verdict

def batch(effs, **kw):
    return [rec(1000 + i, e, **kw) for i, e in enumerate(effs)]


def test_verdict_supported_rejected_deferred_undecidable():
    rule = batch([0.5] * 20)
    v = ev.paired_verdict(batch([0.6] * 18 + [0.45] * 2), rule)
    assert tuple(v) == c.VERDICT_KEYS
    assert (v["verdict"], v["n"], v["n_pos"], v["n_neg"], v["n_tie"]) == ("supported", 20, 18, 2, 0)
    assert v["mean_diff"] == pytest.approx((18 * 0.1 - 2 * 0.05) / 20)
    assert v["p"] == pytest.approx(ev.sign_test_p(18, 2))
    assert v["mean_policy"] == pytest.approx(0.5 + v["mean_diff"]) and v["mean_rule"] == pytest.approx(0.5)

    assert ev.paired_verdict(batch([0.4] * 20), rule)["verdict"] == "rejected"
    assert ev.paired_verdict(batch([0.5] * 20), rule)["verdict"] == "rejected"  # mean_diff 0
    assert ev.paired_verdict(batch([0.51] * 20), rule)["verdict"] == "deferred"  # below min_diff
    assert ev.paired_verdict(batch([0.6] * 14 + [0.45] * 6), rule)["verdict"] == "deferred"  # p = 0.115

    cond = {"headroom_ok": True, "policy_return_ok": False, "rule_return_ok": True}
    assert ev.paired_verdict(batch([0.6] * 20), rule, conditions=cond)["verdict"] == "undecidable"
    cond["policy_return_ok"] = True
    assert ev.paired_verdict(batch([0.6] * 20), rule, conditions=cond)["verdict"] == "supported"


def test_supported_needs_more_wins_than_losses():
    # few large wins, many small losses: mean_diff >= 0.03 but n_pos < n_neg
    rule = batch([0.5] * 40)
    pol = batch([0.9] * 10 + [0.49] * 30)
    v = ev.paired_verdict(pol, rule)
    assert v["mean_diff"] >= 0.03 and v["n_pos"] < v["n_neg"] and v["p"] < 0.05
    assert v["verdict"] == "deferred"


def test_diffs_follow_seed_order_and_ties():
    rule = [rec(5, 0.5), rec(3, 0.5), rec(9, 0.5)]
    pol = [rec(9, 0.5 + 1e-13), rec(5, 0.7), rec(3, 0.4)]
    v = ev.paired_verdict(pol, rule)
    assert [s for s, _ in v["diffs"]] == [3, 5, 9]
    assert v["diffs"][1][1] == pytest.approx(0.2)
    assert (v["n_pos"], v["n_neg"], v["n_tie"]) == (1, 1, 1)


# --- 7. mismatched batches

@pytest.mark.parametrize("change", [
    {"seed": 9999}, {"family": "stage3"}, {"level": 0.5}, {"sensor_radius": 4}, {"rep": 1},
])
def test_mismatched_batches_raise(change):
    rule = batch([0.5] * 5)
    pol = batch([0.6] * 5)
    pol[2] = dataclasses.replace(pol[2], **change)
    with pytest.raises(ValueError):
        ev.paired_verdict(pol, rule)
    with pytest.raises(ValueError):
        ev.paired_verdict(rule, pol)


def test_duplicate_or_empty_batches_raise():
    rule = batch([0.5] * 3)
    with pytest.raises(ValueError):
        ev.paired_verdict(rule + [rule[0]], rule)
    with pytest.raises(ValueError):
        ev.paired_verdict([], rule)


def test_ppo_shield_loads_the_policy_with_shield(monkeypatch):
    import drone_rl.ppo as ppo

    calls = []
    monkeypatch.setattr(ppo, "load_policy", lambda path, **kw: calls.append((path, kw)) or (lambda o, m, s: 6))
    ev.make_policy("ppo+shield:ppo_x_32:100")
    ev.make_policy("ppo:ppo_x_32:100")
    assert calls == [(c.checkpoint_path("ppo_x_32", 100), {"shield": True}),
                     (c.checkpoint_path("ppo_x_32", 100), {})]
