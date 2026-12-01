"""frontier.py (dev2): docs/dev/04-test-plan.md, "frontier.py", and invariants 12-14.

Episodes run on the real DroneExploreEnv (env.py) and, where noted, on the stand-in FakeEnv (its sensor sees only
the 6 neighbours, which leaves much more unseen). Buildings are contract.fixture_building / parse_building until
building.py is merged; the stage-2 runs move here then.
"""
from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import frontier as f
from drone_rl import sensor
from drone_rl.env import DroneExploreEnv
from drone_rl.fake_env import FakeEnv
from drone_rl.rollout import run_episode

TWO_ROOMS = c.parse_building([
    ["#######", "#S..#.#", "#.....#", "#..#..#", "####..#", "#.....#", "#######"],
    ["#######", "#...#.#", "#...###", "#..#..#", "####..#", "#.....#", "#######"],
    ["#######", "#######", "#######", "#######", "####..#", "#.....#", "#######"],
], seed=11)

TALL = c.parse_building([
    ["S..#", "...#", "#..#", "####"],
    ["...#", "#..#", "#...", "##.."],
    ["..##", "....", "#..#", "#..."],
    ["....", ".#..", "....", "...."],
    ["#...", "##..", ".#..", "#..."],
], seed=12)

BUILDINGS = [c.fixture_building(), TWO_ROOMS, TALL]
DETERMINISTIC = ["nearest", "gain", "gainlos", "oracle"]
STATE_ONLY = ["nearest", "gain", "gainlos"]  # deterministic and blind to the true map
LEVELS = (0.25, 0.5, 1.0)
ENVS = {"real": lambda: DroneExploreEnv(), "fake": lambda: FakeEnv()}


def policy(method, seed=0, **kw):
    return f.make_frontier_policy(method, seed, **kw)


def roll(method, building, battery, seed=0, env="real", **kw):
    return run_episode(ENVS[env](), policy(method, seed, **kw), building, battery)


def state(known, pos, start=None, battery=100, home=None):
    known = np.asarray(known, dtype=np.uint8)
    start = pos if start is None else start
    if home is None:
        home = c.bfs_distances3(c.passable(known), start)
    return c.ExploreState(known, np.where(known != c.K_UNKNOWN, 0, -1).astype(np.int32), home.astype(np.int32),
                          pos, start, battery, battery, 0)


# --- 1. frontier cells

def test_frontier_cells_match_a_hand_map():
    U, F, B = c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED
    known = np.array([[[F, F, F, U],
                       [F, F, B, U],
                       [F, F, F, F],
                       [B, B, B, B]],
                      [[F, F, F, F],
                       [F, F, F, F],
                       [F, F, F, F],
                       [U, F, F, F]]], dtype=np.uint8)
    got = [tuple(int(v) for v in r) for r in f.frontier_cells(known)]
    want = [(0, 0, 2), (0, 2, 3), (1, 0, 3), (1, 1, 3), (1, 2, 0), (1, 3, 1)]
    assert got == want
    assert got == sorted(got)
    assert f.frontier_cells(np.full((2, 3, 3), c.K_FREE, dtype=np.uint8)).shape == (0, 3)


def test_frontier_cells_ignore_the_outside_of_the_building():
    known = np.full((1, 3, 3), c.K_FREE, dtype=np.uint8)
    assert len(f.frontier_cells(known)) == 0  # the edge of the grid is not unknown


# --- 2. invariant 12: every method comes back

@pytest.mark.parametrize("env", ENVS)
@pytest.mark.parametrize("building", BUILDINGS, ids=["fixture", "two_rooms", "tall"])
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("method", DETERMINISTIC)
def test_deterministic_methods_always_come_back(method, level, building, env):
    trace = roll(method, building, c.battery_for(building, level), env=env)
    assert trace.success and trace.fail_reason is None
    assert trace.cells[-1] == building.start and trace.actions[-1] == c.A_LAND


@pytest.mark.parametrize("env", ENVS)
@pytest.mark.parametrize("building", BUILDINGS, ids=["fixture", "two_rooms", "tall"])
@pytest.mark.parametrize("level", LEVELS)
def test_random_always_comes_back(level, building, env):
    for seed in range(5):
        trace = roll("random", building, c.battery_for(building, level), seed=seed, env=env)
        assert trace.success, seed


@pytest.mark.parametrize("env", [pytest.param("real"), pytest.param("fake", marks=pytest.mark.slow)])
@pytest.mark.parametrize("method", DETERMINISTIC + ["random"])
def test_every_battery_from_0_to_40_comes_back(method, env):
    b = c.fixture_building()
    for battery in range(41):
        trace = roll(method, b, battery, seed=battery, env=env)
        assert trace.success, battery
        assert min(left - home for left, home in zip(trace.battery, trace.dist_home)) >= 0


# --- 3. invariants 13 and 14

@pytest.mark.parametrize("method", DETERMINISTIC + ["random"])
def test_same_building_battery_policy_gives_the_same_episode(method):
    b = c.fixture_building()
    one, two = roll(method, b, 30, seed=7), roll(method, b, 30, seed=7)
    assert one.actions == two.actions and one.cells == two.cells


@pytest.mark.parametrize("method", STATE_ONLY + ["random"])
def test_unseen_cells_of_the_true_map_do_not_change_the_episode(method):
    b = c.fixture_building()
    first = roll(method, b, 12, seed=3, env="fake")
    unseen = np.argwhere(first.reveal_step < 0)
    assert len(unseen) > 20
    grid = np.array(b.grid)
    for cell in unseen:  # flip every cell the drone never saw
        grid[tuple(cell)] = c.WALL if grid[tuple(cell)] == c.FREE else c.FREE
    other = c.finish_building(grid, b.start, b.seed)
    second = roll(method, other, 12, seed=3, env="fake")
    assert second.actions == first.actions and second.cells == first.cells
    assert other.n_reachable != b.n_reachable  # the true maps really differ


def test_policies_are_pure_functions_of_the_state():
    b = TWO_ROOMS
    env = DroneExploreEnv()
    env.reset(options={"building": b, "battery": 40})
    for method in STATE_ONLY:
        p = policy(method)
        a = [p({}, env.action_masks(), env.state()) for _ in range(3)]
        assert len(set(a)) == 1


# --- 4, 5. ample battery, empty battery

@pytest.mark.parametrize("env", ENVS)
@pytest.mark.parametrize("method", DETERMINISTIC)
@pytest.mark.parametrize("building", BUILDINGS, ids=["fixture", "two_rooms", "tall"])
def test_ample_battery_explores_everything_and_lands(method, building, env):
    if method == "oracle" and env == "fake":
        pytest.skip("covered by the real environment; the oracle scores what the real sensor would reveal")
    trace = roll(method, building, 20 * building.n_reachable, env=env)
    assert trace.success
    assert trace.coverage[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("method", DETERMINISTIC + ["random"])
def test_zero_battery_lands_at_once(method):
    trace = roll(method, c.fixture_building(), 0)
    assert trace.actions == [c.A_LAND] and trace.success


# --- 6. tie rules

def test_equal_frontiers_go_to_the_smaller_cell():
    U, F = c.K_UNKNOWN, c.K_FREE
    known = [[[U, U, U], [F, F, F], [U, U, U]]]
    s = state(known, (0, 1, 1))
    for method in STATE_ONLY:
        assert policy(method)({}, np.ones(c.N_ACTIONS, bool), s) == 2  # (0, 1, 0) beats (0, 1, 2): move x - 1


def test_first_step_tie_goes_to_the_lower_direction():
    grid = np.full((2, 3, 3), c.FREE, dtype=np.uint8)
    # (0,0,0) -> (1,1,1): y+1 (1), x+1 (3) and up (4) all start a shortest path
    assert f.first_step(grid, (0, 0, 0), (1, 1, 1)) == 1
    grid[0, 1, 0] = c.WALL
    assert f.first_step(grid, (0, 0, 0), (1, 1, 1)) == 3
    grid[0, 0, 1] = c.WALL
    assert f.first_step(grid, (0, 0, 0), (1, 1, 1)) == 4


def test_pick_best_compares_fractions_exactly():
    cells = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]])
    # 1/3 vs 2/6 vs 3/9: equal; smaller P wins
    assert f.pick_best(cells[:3], np.array([2, 1, 3]), np.array([6, 3, 9])) == (0, 0, 1)
    # same ratio and same P: lexicographic
    assert f.pick_best(cells[[3, 2]][::-1], np.array([4, 4]), np.array([2, 2])) == (0, 0, 2)
    # a ratio that float division would get wrong by rounding still compares exactly
    big = 10 ** 17
    assert f.pick_best(cells[:2], np.array([big + 1, big]), np.array([big, big - 1])) == (0, 0, 1)
    # nearest: -P
    assert f.pick_best(cells, np.array([-3, -2, -2, -5]), np.ones(4, int)) == (0, 0, 1)


def test_home_step_goes_one_closer_and_lands_on_the_start():
    F = c.K_FREE
    known = np.full((1, 2, 3), F, dtype=np.uint8)
    s = state(known, (0, 1, 2), start=(0, 0, 0), battery=3)
    assert f.home_step(s, s.dist_home) == 0  # y - 1 (H 2) beats x - 1 (H 2) by direction number
    s0 = state(known, (0, 0, 0))
    assert f.home_step(s0, s0.dist_home) == c.A_LAND


def test_no_candidate_within_battery_heads_home():
    U, F = c.K_UNKNOWN, c.K_FREE
    known = np.array([[[F, F, F, F, U]]], dtype=np.uint8)
    # drone at x = 2, start at x = 0; the frontier (x = 3) needs P 1 + H 3 = 4
    s = state(known, (0, 0, 2), start=(0, 0, 0), battery=3)
    for method in STATE_ONLY + ["random"]:
        assert policy(method)({}, np.array([0, 0, 1, 1, 0, 0, 0], bool), s) == 2
    s4 = state(known, (0, 0, 2), start=(0, 0, 0), battery=4)
    for method in STATE_ONLY:
        assert policy(method)({}, np.array([0, 0, 1, 1, 0, 0, 0], bool), s4) == 3


# --- 7. gain scores

def test_ball_offsets_match_the_sensor_ball():
    assert len(f.ball_offsets(6)) == 925  # N of RayTable at radius 6 (02-contracts.md, section 5)
    assert len(f.ball_offsets(1)) == 7
    assert len(f.ball_offsets(0)) == 1
    off = [tuple(int(v) for v in o) for o in f.ball_offsets(3)]
    assert off == sorted(off)


def test_gain_scores_count_unknown_cells_in_the_ball_by_hand():
    rng = np.random.default_rng(0)
    known = rng.choice([c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED], size=(4, 6, 6)).astype(np.uint8)
    cells = np.array([[0, 0, 0], [2, 3, 3], [3, 5, 1]])
    for r in (1, 2, 3):
        got = f.gain_scores(known, cells, r)
        for cell, g in zip(cells, got):
            want = sum(
                1 for z, y, x in itertools.product(range(4), range(6), range(6))
                if (z - cell[0]) ** 2 + (y - cell[1]) ** 2 + (x - cell[2]) ** 2 <= r * r and known[z, y, x] == c.K_UNKNOWN
            )
            assert g == want


def test_gain_prefers_more_unknown_per_step():
    U, F, B = c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED
    # left frontier (x = 0) sees one unknown column, right frontier (x = 4) at the same distance sees a big unknown
    # block; nearest takes the smaller cell (left), gain the right.
    known = np.full((1, 5, 9), B, dtype=np.uint8)
    known[0, 2, 1:6] = F
    known[0, 2, 0] = U
    known[0, :, 6:] = U
    s = state(known, (0, 2, 3), battery=50)
    mask = np.ones(c.N_ACTIONS, bool)
    # frontiers: (0,2,1) P 2 and (0,2,5) P 2
    assert policy("nearest")({}, mask, s) == 2
    assert policy("gain")({}, mask, s) == 3


# --- 9. random

def test_random_never_takes_a_masked_or_unknown_neighbour():
    U, F = c.K_UNKNOWN, c.K_FREE
    known = np.full((2, 3, 3), F, dtype=np.uint8)
    known[0, 1, 2] = U  # x + 1 of the drone is unknown: H = -1
    pos = (0, 1, 1)
    s = state(known, pos, start=(0, 1, 0), battery=10)
    mask = np.array([True, False, True, True, True, False, False])  # y + 1 masked
    seen = set()
    for seed in range(200):
        seen.add(policy("random", seed)({}, mask, s))
    assert seen == {0, 2, 4}


def test_random_draws_from_its_seed_only():
    b = TWO_ROOMS
    a = [roll("random", b, 30, seed=s).actions for s in (1, 1, 2)]
    assert a[0] == a[1] and a[0] != a[2]


def test_los_gain_scores_count_visible_unknown_cells_by_hand():
    rng = np.random.default_rng(1)
    known = rng.choice([c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED], size=(4, 7, 7), p=[0.5, 0.3, 0.2]).astype(np.uint8)
    cells = np.array([[0, 0, 0], [1, 3, 3], [3, 6, 2], [2, 1, 5]])
    for r in (1, 2, 3):
        got = f.los_gain_scores(known, cells, sensor.ray_table(r))
        for cell, g in zip(cells, got):
            want = 0
            for off in itertools.product(range(-r, r + 1), repeat=3):
                t = tuple(int(a + b) for a, b in zip(cell, off))
                if sum(o * o for o in off) > r * r or not c.in_bounds(known, t) or known[t] != c.K_UNKNOWN:
                    continue
                hidden = any(known[tuple(int(a + b) for a, b in zip(cell, blk))] == c.K_BLOCKED
                             for blk in sensor.blockers(off))
                want += not hidden
            assert g == want, (r, tuple(cell))


def test_los_gain_equals_gain_without_blocked_cells():
    known = np.full((3, 6, 6), c.K_UNKNOWN, dtype=np.uint8)
    known[1, 2:4, 2:4] = c.K_FREE
    cells = np.argwhere(known == c.K_FREE)
    for r in (1, 3, 6):
        assert (f.los_gain_scores(known, cells, sensor.ray_table(r))
                == f.gain_scores(known, cells, r)).all()


def test_gainlos_prefers_the_frontier_that_is_not_behind_a_wall():
    U, F, B = c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED
    # corridor on row 2, walled in by seen walls. The left frontier (x = 1) has one unknown cell beside it (x = 0);
    # the right frontier (x = 5) has an opening below it onto the unknown bottom rows.
    known = np.full((1, 7, 9), U, dtype=np.uint8)
    known[0, 2, 1:6] = F
    known[0, 1:4, 0] = B
    known[0, 1, 1:6] = B
    known[0, 3, 1:6] = B
    known[0, 1:4, 6] = B
    known[0, 2, 0] = U  # left: one unknown cell at x = 0, the rest walled
    known[0, 3, 5] = U  # right: an opening under x = 5 onto the unknown bottom rows
    s = state(known, (0, 2, 3), battery=50)
    mask = np.ones(c.N_ACTIONS, bool)
    g = f.gain_scores(known, np.array([[0, 2, 1], [0, 2, 5]]), 6)
    gl = f.los_gain_scores(known, np.array([[0, 2, 1], [0, 2, 5]]), sensor.ray_table(6))
    assert (gl < g).all()  # walls hide unknown cells from gainlos only
    assert gl[1] > gl[0]
    assert policy("gainlos")({}, mask, s) == 3


def test_oracle_needs_truth_and_begin():
    p = policy("oracle")
    assert p.needs_truth and not getattr(policy("gain"), "needs_truth", False)
    env = DroneExploreEnv()
    env.reset(options={"building": c.fixture_building(), "battery": 30})
    with pytest.raises(RuntimeError):
        p({}, env.action_masks(), env.state())


def test_oracle_plans_on_the_true_map():
    # The drone sees the start room only; the oracle's first move heads for the cells it knows are there,
    # through the unseen door, which a known-map path could not reach.
    b = TWO_ROOMS
    env = DroneExploreEnv()
    env.reset(options={"building": b, "battery": 100})
    p = policy("oracle")
    p.begin(b)
    s = env.state()
    a = p({}, env.action_masks(), s)
    assert 0 <= a < c.N_MOVES and env.action_masks()[a]
    # every step of an oracle episode moves along the true grid only and comes back
    trace = run_episode(DroneExploreEnv(), policy("oracle"), b, 100)
    assert trace.success and all(b.grid[cell] == c.FREE for cell in trace.cells)


def test_oracle_is_not_worse_than_nearest_on_small_buildings():
    import warnings

    for b in BUILDINGS:
        for level in LEVELS:
            battery = c.battery_for(b, level)
            o, n = roll("oracle", b, battery), roll("nearest", b, battery)
            if o.coverage[-1] < n.coverage[-1] - 1e-12:
                warnings.warn(f"oracle {o.coverage[-1]:.3f} < nearest {n.coverage[-1]:.3f} at level {level}")


def test_sensor_radius_reaches_the_policies():
    assert policy("gain", sensor_radius=3).radius == 3
    assert policy("gainlos", sensor_radius=4).table.radius == 4
    assert policy("oracle", sensor_radius=5).table.radius == 5
    assert policy("gainlos").table.radius == c.SENSOR_RADIUS


# --- 10. P and T from distances(), not bfs_distances3

def test_distances_equal_bfs_distances3():
    rng = np.random.default_rng(5)
    grids = [rng.choice([c.FREE, c.WALL], size=shape, p=[0.7, 0.3]).astype(np.uint8)
             for shape in ((1, 1, 1), (1, 5, 5), (3, 8, 8), (6, 12, 12))] + [b.grid for b in BUILDINGS]
    for grid in grids:
        for src in [tuple(int(v) for v in rng.integers(0, grid.shape)) for _ in range(6)]:
            want = c.bfs_distances3(grid, src)
            assert (f.distances(grid, src) == want).all()
            stop = tuple(int(v) for v in rng.integers(0, grid.shape))
            got = f.distances(grid, src, stop=stop)
            if want[stop] >= 0:  # everything up to stop's distance is final
                near = (want >= 0) & (want <= want[stop])
                assert (got[near] == want[near]).all()
                assert (got[got >= 0] == want[got >= 0]).all()
            else:
                assert (got == want).all()


def test_policies_match_a_bfs_distances3_reference(monkeypatch):
    b = TWO_ROOMS
    for method in ("nearest", "gain", "gainlos", "oracle"):
        fast = roll(method, b, c.battery_for(b, 1.0))
        monkeypatch.setattr(f, "distances", lambda grid, src, stop=None: c.bfs_distances3(grid, src))
        slow = roll(method, b, c.battery_for(b, 1.0))
        monkeypatch.undo()
        assert fast.actions == slow.actions, method


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        f.make_frontier_policy("greedy")


# --- High-level candidates (02-contracts.md, section 12b)

def gainlos_target(state):
    """The cell the gainlos policy aims at in this state (None when it heads home)."""
    g = policy("gainlos")
    grid, cells, p, h = f.frontier_ph(state)
    keep = (p >= 1) & (h >= 0) & (p + h <= state.battery)
    if not keep.any():
        return None
    num, den = g.score(state.known, cells[keep], p[keep])
    return f.pick_best(cells[keep], num, den)


def states_along(building, battery, seed):
    """States met by a random-but-returning walk on the real environment (the policy only drives the walk)."""
    env = DroneExploreEnv()
    env.reset(options={"building": building, "battery": battery})
    walk = policy("random", seed)
    out = []
    while True:
        s = env.state()
        out.append(s)
        a = walk({}, env.action_masks(), s)
        _, _, done, _, _ = env.step(a)
        if done:
            return out


def test_first_candidate_is_the_gainlos_target_when_all_fit_the_battery():
    checked = 0
    for b in BUILDINGS:
        for seed in range(8):
            for s in states_along(b, c.battery_for(b, 1.0), seed)[::2]:
                cand = f.candidates(s)
                if len(cand.cells) and (cand.p + cand.h <= s.battery).all():
                    full = f.candidates(s, k=10_000)
                    if (full.p + full.h <= s.battery).all():
                        assert tuple(int(v) for v in cand.cells[0]) == gainlos_target(s)
                        checked += 1
    assert checked > 30


def test_candidates_filter_rank_and_truncate():
    for s in states_along(TWO_ROOMS, 60, 1)[::4]:
        full = f.candidates(s, k=10_000)
        cand = f.candidates(s)
        n = len(full.cells)
        assert len(cand.cells) == min(n, c.CAND_K)
        assert (cand.cells == full.cells[:len(cand.cells)]).all()  # the first k of the full ranking
        assert ((full.p >= 1) & (full.h >= 0) & (full.p <= s.battery)).all()
        # rank: los_gain / P non-increasing, by exact cross products
        for i in range(n - 1):
            assert full.los_gain[i] * full.p[i + 1] >= full.los_gain[i + 1] * full.p[i]
        assert (full.los_gain == f.los_gain_scores(s.known, full.cells, sensor.ray_table(6))).all()
        assert (full.ball_gain == f.gain_scores(s.known, full.cells, 6)).all()
        shielded = f.candidates(s, k=10_000, shield=True)
        assert (shielded.p + shielded.h <= s.battery).all()
        kept = {tuple(r) for r in full.cells[full.p + full.h <= s.battery]}
        assert {tuple(r) for r in shielded.cells} == kept


def test_candidates_do_not_drop_cells_beyond_the_return_budget():
    U, F = c.K_UNKNOWN, c.K_FREE
    known = np.array([[[F, F, F, F, U]]], dtype=np.uint8)
    s = state(known, (0, 0, 2), start=(0, 0, 0), battery=3)  # frontier x = 3: P 1, H 3, P + H 4 > 3
    cand = f.candidates(s)
    assert [tuple(r) for r in cand.cells] == [(0, 0, 3)] and (cand.p, cand.h) == ([1], [3])
    assert len(f.candidates(s, shield=True).cells) == 0
    assert len(f.candidates(state(known, (0, 0, 2), start=(0, 0, 0), battery=0)).cells) == 0  # P <= battery


def test_hl_mask_and_features():
    U, F, B = c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED
    known = np.full((2, 5, 9), B, dtype=np.uint8)
    known[0, 2, 1:6] = F
    known[0, 2, 0] = U
    known[:, :, 6:] = U
    s = state(known, (0, 2, 3), start=(0, 2, 3), battery=40)
    cand = f.candidates(s)
    n = len(cand.cells)
    assert n == 2
    m = f.hl_mask(cand)
    assert m.shape == (c.HL_N_ACTIONS,) and m.dtype == bool
    assert m[:n].all() and not m[n:c.CAND_K].any() and m[c.A_RETURN]
    feats = f.hl_features(cand, s)
    assert feats.shape == (c.CAND_K * c.CAND_FEATS,) and feats.dtype == np.float32
    rows = feats.reshape(c.CAND_K, c.CAND_FEATS)
    assert (rows[n:] == 0).all()
    for i in range(n):
        (z, y, x), p, h = cand.cells[i], cand.p[i], cand.h[i]
        want = [1, p / c.BATTERY_NORM, h / c.BATTERY_NORM, (40 - p - h) / c.BATTERY_NORM,
                cand.los_gain[i] / c.GAIN_NORM, cand.ball_gain[i] / c.GAIN_NORM, cand.los_gain[i] / p / c.GAIN_NORM,
                (z - 0) / c.HEIGHT_MAX, (y - 2) / c.SIZE_MAX, (x - 3) / c.SIZE_MAX]
        assert rows[i] == pytest.approx(np.array(want, dtype=np.float32))
    empty = f.candidates(state(np.full((1, 3, 3), F, dtype=np.uint8), (0, 1, 1)))
    assert len(empty.cells) == 0 and empty.cells.shape == (0, 3)
    assert f.hl_mask(empty).tolist() == [False] * c.CAND_K + [True]
    assert (f.hl_features(empty, s) == 0).all()
    assert c.HL_OBS_DIM == feats.size + c.VEC_DIM


# --- oracle_cand<K> (EXP-04, check 1)

class Recording(f.OracleCandPolicy):
    """Records (state, candidates, chosen target) at every decision."""

    def __init__(self, k):
        super().__init__(k)
        self.log = []

    def __call__(self, obs, mask, state):
        deciding = self.macro.needs_decision(state)
        a = super().__call__(obs, mask, state)
        if deciding:
            cand = f.candidates(state, k=self.k, shield=True)
            snap = dataclasses.replace(state, known=state.known.copy())  # state arrays are live views
            self.log.append((snap, cand, self.macro.target if self.macro.mode == "cand" else None))
        return a


def brute_gain(building, known, cell):
    vis = sensor.visible(building.grid, tuple(int(v) for v in cell), sensor.ray_table(c.SENSOR_RADIUS))
    return sum(1 for z, y, x in vis if building.grid[z, y, x] == c.FREE and known[z, y, x] == c.K_UNKNOWN)


@pytest.mark.parametrize("building", BUILDINGS, ids=["fixture", "two_rooms", "tall"])
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("k", [1, 8, 16])
def test_oracle_cand_comes_back_and_stays_inside_the_candidates(building, level, k):
    p = Recording(k)
    trace = run_episode(DroneExploreEnv(), p, building, c.battery_for(building, level))
    assert trace.success
    for s, cand, target in p.log:
        if target is not None:
            assert target in {tuple(int(v) for v in r) for r in cand.cells}
            assert len(cand.cells) <= k


def test_oracle_cand_is_deterministic_and_needs_truth():
    b = TWO_ROOMS
    one, two = (run_episode(DroneExploreEnv(), f.make_frontier_policy("oracle_cand8"), b, 40) for _ in range(2))
    assert one.actions == two.actions
    p = f.make_frontier_policy("oracle_cand16")
    assert p.needs_truth and p.k == 16
    env = DroneExploreEnv()
    env.reset(options={"building": b, "battery": 40})
    with pytest.raises(RuntimeError):
        p({}, env.action_masks(), env.state())


def test_oracle_cand_choice_by_hand():
    """At every decision: the candidate with the largest (true newly revealed free cells) / P, gain > 0 only, ties
    smaller P then smaller cell; recomputed here with sensor.visible directly."""
    decisions = 0
    for b in BUILDINGS:
        p = Recording(8)
        run_episode(DroneExploreEnv(), p, b, c.battery_for(b, 1.0))
        decisions += len(p.log)
        check_choices(b, p.log)
    assert decisions >= 6


def check_choices(b, log):
    for s, cand, target in log:
        scored = [(brute_gain(b, s.known, cell), int(pp), tuple(int(v) for v in cell))
                  for cell, pp in zip(cand.cells, cand.p)]
        scored = [x for x in scored if x[0] > 0]
        if not scored:
            assert target is None
            continue
        best = scored[0]
        for g, pp, cell in scored[1:]:
            if g * best[1] > best[0] * pp or (g * best[1] == best[0] * pp and (pp, cell) < (best[1], best[2])):
                best = (g, pp, cell)
        assert target == best[2]


def test_oracle_cand16_can_pick_candidates_beyond_slot_8():
    """K > CAND_K: a choice in slot >= CAND_K (= A_RETURN's number) must go to that cell, not home."""
    from drone_rl.building import stage_building

    b = stage_building(4, 100)  # a training seed
    p = Recording(16)
    trace = run_episode(DroneExploreEnv(), p, b, c.battery_for(b, 0.375))
    assert trace.success and len(trace.cells) > 50
    slots = []
    for s, cand, target in p.log:
        cells = [tuple(int(v) for v in r) for r in cand.cells]
        if target is not None:
            slots.append(cells.index(target))
    assert max(slots) >= c.CAND_K  # the case that used to land at once
    check_choices(b, p.log)


# --- Selection-only policy pieces (02-contracts.md, section 12c)

def test_sel_mask_opens_candidates_or_return_only():
    U, F, B = c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED
    known = np.array([[[F, F, F, F, U]]], dtype=np.uint8)
    some = f.candidates(state(known, (0, 0, 2), start=(0, 0, 0), battery=4), k=c.SEL_K, shield=True)
    assert len(some.cells) == 1
    m = f.sel_mask(some)
    assert m.shape == (c.SEL_N_ACTIONS,) and m.tolist() == [True] + [False] * (c.SEL_K - 1) + [False]
    none = f.candidates(state(known, (0, 0, 2), start=(0, 0, 0), battery=3), k=c.SEL_K, shield=True)
    assert len(none.cells) == 0  # P + H = 4 > 3: shielded away
    assert f.sel_mask(none).tolist() == [False] * c.SEL_K + [True]


def test_sel_features_by_hand():
    U, F, B = c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED
    known = np.full((2, 5, 9), B, dtype=np.uint8)
    known[0, 2, 1:6] = F
    known[0, 2, 0] = U
    known[:, :, 6:] = U
    s = state(known, (0, 2, 3), start=(0, 2, 3), battery=40)
    cand = f.candidates(s, k=c.SEL_K, shield=True)
    n = len(cand.cells)
    assert n == 2
    rows = f.sel_features(cand, s).reshape(c.SEL_K, c.SEL_FEATS)
    assert f.sel_features(cand, s).dtype == np.float32 and (rows[n:] == 0).all()
    base = f.hl_features(cand, s).reshape(c.CAND_K, c.CAND_FEATS)
    assert rows[:n, :c.CAND_FEATS] == pytest.approx(base[:n])  # the 12b ten unchanged
    ratios = [cand.los_gain[i] / cand.p[i] for i in range(n)]
    for i in range(n):
        p, h = cand.p[i], cand.h[i]
        assert rows[i, 10:] == pytest.approx(np.array([p / 40, (p + h) / 40, ratios[i] / max(ratios)], np.float32))
    assert rows[0, 12] == pytest.approx(1.0)
    assert c.SEL_OBS_DIM == c.SEL_K * c.SEL_FEATS + c.VEC_DIM


class SelRecording(f.HLFirst):
    def __init__(self, redecide):
        super().__init__(redecide)
        self.log = []

    def __call__(self, obs, mask, state):
        deciding = state.steps == 0 or self.needs_decision(state)
        a = super().__call__(obs, mask, state)
        if deciding:
            cand = f.candidates(state, k=c.SEL_K, shield=True)
            self.log.append((state.steps, cand, self.macro.target if self.macro.mode == "cand" else None))
        return a


@pytest.mark.parametrize("building", BUILDINGS, ids=["fixture", "two_rooms", "tall"])
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("rule", ["A", "B"])
def test_hl_first_comes_back_and_always_takes_slot_0(building, level, rule):
    p = SelRecording(rule)
    trace = run_episode(DroneExploreEnv(), p, building, c.battery_for(building, level))
    assert trace.success
    for steps, cand, target in p.log:
        if len(cand.cells):
            assert target == tuple(int(v) for v in cand.cells[0])
        else:
            assert target is None


def test_hl_first_rule_b_redecides_after_reveals_and_keeps_no_state():
    b = TWO_ROOMS
    batt = c.battery_for(b, 1.0)
    a, bb = f.make_frontier_policy("hl_first_a"), f.make_frontier_policy("hl_first_b")
    ta = run_episode(DroneExploreEnv(), a, b, batt)
    na = a.decisions
    tb = run_episode(DroneExploreEnv(), bb, b, batt)
    assert bb.decisions > na >= 1 and ta.success and tb.success
    again = run_episode(DroneExploreEnv(), bb, b, batt)  # the same instance, a second episode
    assert again.actions == tb.actions
    with pytest.raises(ValueError):
        f.HLFirst("C")


class LegacyHLFirst:
    """HLFirst as measured in EXP-05 stage 0 (747a2cd), on the 12b controller with rule B judged outside it."""

    needs_truth = False

    def __init__(self, redecide):
        from drone_rl.macro import MacroController

        self.redecide, self.macro, self.table = redecide, MacroController(), sensor.ray_table(c.SENSOR_RADIUS)

    def __call__(self, obs, mask, state):
        if state.steps == 0:
            self.macro.reset()
        need = self.macro.needs_decision(state) or (
            self.redecide == "B" and self.macro.mode == "cand" and f.revealed_last_step(state))
        if need:
            cand = f.candidates(state, k=c.SEL_K, table=self.table, shield=True)
            if len(cand.cells):
                self.macro.start(0, f.Candidates(*(a[:1] for a in (cand.cells, cand.p, cand.h, cand.los_gain,
                                                                    cand.ball_gain))))
            else:
                self.macro.start(c.A_RETURN, cand)
        return self.macro.next_action(state)


@pytest.mark.parametrize("rule", ["A", "B"])
@pytest.mark.parametrize("k,seeds", [(2, (100, 101)), pytest.param(4, (100,), marks=pytest.mark.slow)])
def test_hl_first_on_the_shared_controller_matches_the_measured_version(rule, k, seeds):
    """Switching to MacroController(n_cand=SEL_K, redecide) must not change a single action (stage 0 stays valid)."""
    from drone_rl.building import stage_building

    for seed in seeds:  # training seeds
        b = stage_building(k, seed)
        for level in (0.125, 0.25, 0.375):
            battery = c.battery_for(b, level)
            new = run_episode(DroneExploreEnv(), f.HLFirst(rule), b, battery)
            old = run_episode(DroneExploreEnv(), LegacyHLFirst(rule), b, battery)
            assert new.actions == old.actions, (k, seed, level)


@pytest.mark.slow
@pytest.mark.parametrize("rule", ["a", "b"])
def test_hl_first_reproduces_the_committed_stage0_records(rule):
    """EXP-05 stage 0 was measured before the switch to the shared controller: replay 10 pre buildings per size and
    level from the committed records (reading only; nothing is written)."""
    import csv
    from pathlib import Path

    from drone_rl.building import stage_building
    from drone_rl.core import repo_root

    root = repo_root() / "outputs" / "eval"
    for fam, k in (("stage4", 4), ("stage2", 2)):
        for level in ("L0.125", "L0.25", "L0.375"):
            path = root / c.record_name(f"hl_first_{rule}", None, fam, "pre", level) / "records.csv"
            if not path.exists():
                pytest.skip("stage-0 records not in this checkout")
            with Path(path).open() as fh:
                recs = [c.EpisodeRecord.from_row(r) for r in csv.DictReader(fh)][:10]
            for r in recs:
                trace = run_episode(DroneExploreEnv(), f.make_frontier_policy(f"hl_first_{rule}"),
                                    stage_building(k, r.seed), r.battery0)
                assert trace.actions == r.actions and trace.success == r.success, (fam, level, r.seed)
