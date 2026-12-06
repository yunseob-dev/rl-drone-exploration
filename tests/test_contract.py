"""The shared contract: fixture, building helper, battery, stages, seeds, record round trip, paths."""
import csv
import io
import json

import numpy as np
import pytest

from drone_rl import contract as c


def test_fixture_building_matches_the_hand_count():
    b = c.fixture_building()
    assert b.grid.shape == (4, 8, 8) and b.size == 8 and b.height == 4
    assert b.start == (0, 0, 0) and b.grid[b.start] == c.FREE
    assert b.n_reachable == 217  # 256 cells - 39 wall cells, all free cells reachable
    assert b.floor_cells == 57  # 64 columns - the 7 fully walled ones on row 5
    assert b.grid[0, 5, 6] == c.FREE and b.grid[1, 5, 6] == c.FREE  # the door, levels 0-1
    assert b.grid[2, 5, 6] == c.WALL and b.grid[3, 5, 6] == c.WALL  # its lintel
    assert b.grid[1, 7, 2] == c.WALL and b.grid[0, 7, 2] == c.FREE  # desk with free space under it
    assert not b.grid.flags.writeable


def test_finish_building_rejects_a_bad_start_and_bad_grids():
    grid = np.zeros((2, 4, 4), dtype=np.uint8)
    grid[0, 1, 1] = c.WALL
    with pytest.raises(ValueError):
        c.finish_building(grid, (0, 1, 1), 0)
    with pytest.raises(ValueError):
        c.finish_building(grid, (2, 0, 0), 0)
    with pytest.raises(ValueError):
        c.finish_building(np.zeros((2, 4, 5), dtype=np.uint8), (0, 0, 0), 0)
    with pytest.raises(ValueError):
        c.finish_building(np.full((2, 4, 4), 7, dtype=np.uint8), (0, 0, 0), 0)


def test_finish_building_counts_only_what_start_can_reach():
    grid = np.zeros((1, 4, 4), dtype=np.uint8)
    grid[0, :, 2] = c.WALL  # column x = 3 is cut off
    b = c.finish_building(grid, (0, 0, 0), 5, {"note": "x"})
    assert b.n_reachable == 8 and b.floor_cells == 8
    assert b.seed == 5 and b.params["note"] == "x"


def test_parse_building_needs_exactly_one_start():
    with pytest.raises(ValueError):
        c.parse_building((("..", ".."),))
    with pytest.raises(ValueError):
        c.parse_building((("S.", ".S"),))


def test_passable_keeps_only_known_free_cells():
    known = np.array([[[c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED]]], dtype=np.uint8)
    assert c.passable(known).tolist() == [[[c.WALL, c.FREE, c.WALL]]]
    assert c.passable(known).dtype == np.uint8


def test_battery_grows_with_level_and_never_drops_below_one():
    b = c.fixture_building()
    assert c.battery_ref(b) == max(1, round(c.C_BATTERY * b.floor_cells))
    levels = [0.0, 0.25, 0.5, 1.0, 1.5]
    got = [c.battery_for(b, lv) for lv in levels]
    assert got == sorted(got) and got[0] >= 1 and got[-1] > got[1]


def test_stages_are_numbered_from_one_and_stage4_reuses_stage3_buildings():
    assert [s["stage"] for s in c.STAGES] == list(range(1, len(c.STAGES) + 1))
    for s in c.STAGES:
        assert set(s) == {"stage", "name", "size", "height", "gen", "levels"}
        assert s["size"] <= c.SIZE_MAX and s["height"] <= c.HEIGHT_MAX
        assert 0 < s["levels"][0] <= s["levels"][1]
    assert c.stage(3)["gen"] == c.stage(4)["gen"] and c.stage(3)["size"] == c.stage(4)["size"]
    assert set(c.PROMOTE_COVERAGE) == {s["stage"] for s in c.STAGES[:-1]}
    with pytest.raises(KeyError):
        c.stage(99)


def test_seed_sets_do_not_overlap():
    lo, hi = c.TRAIN_SEED_RANGE
    seen = set(range(lo, hi))
    for name, seeds in c.SEED_SETS.items():
        assert seen.isdisjoint(seeds), name
        seen |= set(seeds)
    assert len(c.SEED_SETS["hyp"]) == 200 and len(c.SEED_SETS["pre"]) == 200


def test_shapes_follow_the_constants():
    assert c.N_ACTIONS == c.N_MOVES + 1 == len(c.DIRS3) + 1 and c.A_LAND == c.N_MOVES
    assert c.MAP_CHANNELS == 3 * c.HEIGHT_MAX and c.VIEW % 2 == 1
    assert len({c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED}) == 3


def _record(**over) -> c.EpisodeRecord:
    base = dict(
        method="nearest", run="nearest", pct=None, family="stage4", seed=3_000_000, size=32, height=6,
        level=0.25, battery0=80, rep=0, sensor_radius=c.SENSOR_RADIUS, success=True, fail_reason=None, steps=79, coverage=0.4375, eff_coverage=0.4375,
        battery_left=1, n_reachable=3000, floor_cells=640, home_dist_end=0, returning_at_end=None,
        neg_margin_step=None, mean_z=1.5, decide_ms=12.25, actions=[3, 3, 1, 6],
    )
    return c.EpisodeRecord(**{**base, **over})


@pytest.mark.parametrize("over", [
    {},
    {"success": False, "fail_reason": c.FAIL_BATTERY_OUT, "eff_coverage": 0.0, "returning_at_end": True,
     "neg_margin_step": 41, "home_dist_end": 9, "battery_left": 0},
    {"level": None, "returning_at_end": False, "actions": []},
    {"method": "ppo+shield", "run": "ppo_curr_32", "pct": 100, "sensor_radius": 4},
])
def test_episode_record_survives_a_csv_round_trip(over):
    rec = _record(**over)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=c.EVAL_RECORD_COLUMNS)
    writer.writeheader()
    writer.writerow(rec.to_row())
    buf.seek(0)
    back = c.EpisodeRecord.from_row(next(csv.DictReader(buf)))
    assert back == rec
    assert tuple(rec.to_row()) == c.EVAL_RECORD_COLUMNS


def test_paths_live_under_the_output_root_of_the_main_tree():
    for p in (c.checkpoint_path("r", 25), c.train_log_path("r"), c.eval_records_path("n"), c.exp_dir("e"),
              c.scene_dir("s")):
        assert c.OUTPUT_ROOT in p.parents
    assert c.checkpoint_path("r", 25).name == "ckpt_p025.zip"
    assert ".worktrees" not in c.OUTPUT_ROOT.parts


def test_record_columns_are_the_documented_ones_in_order():
    assert c.EVAL_RECORD_COLUMNS == (
        "method", "run", "pct", "family", "seed", "size", "height", "level", "battery0", "rep", "sensor_radius",
        "success", "fail_reason", "steps", "coverage", "eff_coverage", "battery_left", "n_reachable",
        "floor_cells", "home_dist_end", "returning_at_end", "neg_margin_step", "mean_z", "decide_ms", "actions",
    )
    assert len(set(c.SUMMARY_KEYS)) == len(c.SUMMARY_KEYS) and "diffs" in c.VERDICT_KEYS


def test_record_names_follow_the_rule_and_never_collide():
    assert c.record_name("nearest", "nearest", "stage4", "hyp", "L0.25") == "nearest_stage4_hyp_L0250"
    assert c.record_name("ppo", "ppo_curr_32", "stage4", "hyp", "L0.25", pct=100) == \
        "ppo_curr_32_p100_stage4_hyp_L0250"
    assert c.record_name("ppo+shield", "ppo_curr_32", "stage4", "hyp", "L0.25", pct=100) == \
        "ppo_curr_32_shield_p100_stage4_hyp_L0250"
    assert c.record_name("gain", None, "stage4", "pre", "B120") == "gain_stage4_pre_B120"
    assert c.record_name("gain", None, "stage4", "pre", "L0.125", sensor_radius=4) == "gain_stage4_pre_L0125_r4"
    assert c.record_name("gain", None, "stage4", "pre", "L1.5", sensor_radius=c.SENSOR_RADIUS) == \
        "gain_stage4_pre_L1500"
    names = {c.record_name(m, "ppo_x_16" if m.startswith("ppo") else m, "stage2", "val", "L0.5",
                           pct=25 if m.startswith("ppo") else None) for m in c.METHODS}
    assert len(names) == len(c.METHODS)
    for bad in (dict(method="ppo", run="r"), dict(method="nearest", run="nearest", pct=0),
                dict(method="nope", run="x")):
        with pytest.raises(ValueError):
            c.record_name(bad["method"], bad["run"], "stage4", "hyp", "L0.25", pct=bad.get("pct"))
    with pytest.raises(ValueError):
        c.record_name("nearest", None, "stage4", "hyp", "0.25")
    with pytest.raises(ValueError):
        c.record_name("nearest", None, "stage4", "test", "L0.25")


def test_beam_and_lintel_depths_leave_room_in_every_stage():
    for s in c.STAGES:
        assert 0 <= c.LINTEL_DEPTH < s["height"] and 1 <= c.BEAM_DEPTH < s["height"]


def test_run_meta_records_commit_versions_and_the_run_arguments(tmp_path):
    path = c.write_run_meta(tmp_path / "run", seed=3, stages=(1, 2))
    meta = json.loads(path.read_text())
    assert path.name == "meta.json" and meta["seed"] == 3 and meta["stages"] == [1, 2]
    assert len(meta["commit"]) == 40 and meta["versions"]["numpy"] == np.__version__
    assert {"dirty", "command", "python", "machine", "time_utc", "branch"} <= set(meta)


def test_run_meta_ignores_changes_under_outputs(tmp_path, monkeypatch):
    calls = []
    real = c._git

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(c, "_git", spy)
    c.run_meta()
    status = [a for a in calls if a[0] == "status"][0]
    assert ":(exclude)outputs" in status
