"""env.py: docs/dev/04-test-plan.md, env 1-15 and invariants 5-11, 17 (fixture buildings until the generator)."""
import pickle

import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl.env import DroneExploreEnv
from drone_rl.rollout import random_policy, run_episode

FIX = c.fixture_building()
INFO_KEYS = {"success", "fail_reason", "coverage", "battery", "dist_home", "new_free", "steps", "stage"}

# A second small building: two floors joined by a shaft, start not at a corner.
OTHER = c.parse_building([
    ["######", "#....#", "#.S..#", "#....#", "######", "######"],
    ["######", "#...##", "#....#", "##...#", "#....#", "######"],
    ["......", "......", "......", "......", "......", "......"],
])


class FixtureSampler:
    """Test sampler: picks one of two hand-made buildings and a battery from the env's rng."""

    def __call__(self, rng):
        b = (FIX, OTHER)[int(rng.integers(2))]
        return b, int(rng.integers(5, 40)), 9


def make(**kw):
    return DroneExploreEnv(FixtureSampler(), **kw)


def _check_invariants(env, info, prev_cov):
    s = env.state()
    b = env.building
    known = s.known
    assert ((known == c.K_FREE) <= (b.grid == c.FREE)).all()
    assert ((known == c.K_BLOCKED) <= (b.grid == c.WALL)).all()
    assert prev_cov - 1e-12 <= info["coverage"] <= 1.0 + 1e-12
    assert info["coverage"] == pytest.approx((known == c.K_FREE).sum() / b.n_reachable, abs=1e-12)
    assert known[s.pos] == c.K_FREE and s.dist_home[s.pos] >= 0
    assert (s.dist_home == c.bfs_distances3(c.passable(known), b.start)).all()
    assert ((s.reveal_step >= 0) == (known != c.K_UNKNOWN)).all()
    assert s.reveal_step.max() <= s.steps
    assert set(info) == INFO_KEYS
    return info["coverage"]


def _move_mask_from_known(s):
    out = []
    for a in range(c.N_MOVES):
        n = c.neighbor(s.pos, a)
        out.append(c.in_bounds(s.known, n) and s.known[n] == c.K_FREE and s.battery > 0)
    return np.array(out)


def test_spaces_and_determinism():
    env = make()
    assert env.action_space.n == c.N_ACTIONS
    assert env.observation_space["map"].shape == (c.MAP_CHANNELS, c.VIEW, c.VIEW)
    assert env.observation_space["map"].dtype == np.uint8 and env.observation_space["map"].high.max() == 1
    assert env.observation_space["vec"].shape == (c.VEC_DIM,)
    obs, _ = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    obs2, _ = env.step(int(np.flatnonzero(env.action_masks())[0]))[:2]
    assert env.observation_space.contains(obs2)
    a, _ = env.reset(seed=11)
    b, _ = make().reset(seed=11)
    assert (a["map"] == b["map"]).all() and (a["vec"] == b["vec"]).all()


def test_map_channels_and_orientation():
    env = DroneExploreEnv()
    obs, _ = env.reset(options={"building": FIX, "battery": 30})
    m = obs["map"]
    assert m.shape == (c.MAP_CHANNELS, c.VIEW, c.VIEW) and m.dtype == np.uint8
    h = c.VIEW // 2
    known = env.state().known
    for z in range(FIX.height):
        for i in range(c.VIEW):
            for j in range(c.VIEW):
                y, x = i - h, j - h  # start is (0, 0, 0)
                if 0 <= y < 8 and 0 <= x < 8:
                    ch = {c.K_FREE: 0, c.K_BLOCKED: 1, c.K_UNKNOWN: 2}[int(known[z, y, x])]
                    assert m[3 * z + ch, i, j] == 1 and m[3 * z:3 * z + 3, i, j].sum() == 1
                else:
                    assert m[3 * z:3 * z + 3, i, j].sum() == 0
    assert m[3 * FIX.height:].sum() == 0  # levels the building does not have
    assert known[0, 2, 2] == c.K_BLOCKED and m[1, h + 2, h + 2] == 1  # shelf seen at (y, x) = (2, 2)
    assert m[0, h, h] == 1 and m[2, h, h] == 0


def test_vec_by_hand():
    env = DroneExploreEnv()
    obs, _ = env.reset(options={"building": FIX, "battery": 30})
    seen = np.count_nonzero(env.state().known) / FIX.grid.size
    np.testing.assert_allclose(obs["vec"], [30 / c.BATTERY_NORM, 0, 0, 0, 0, 30 / c.BATTERY_NORM, 0, seen], rtol=1e-6)
    obs, *_ = env.step(3)  # x + 1
    obs, *_ = env.step(4)  # up
    seen = np.count_nonzero(env.state().known) / FIX.grid.size
    np.testing.assert_allclose(obs["vec"], [28 / c.BATTERY_NORM, -1 / c.HEIGHT_MAX, 0, -1 / c.SIZE_MAX,
                                            2 / c.BATTERY_NORM, 26 / c.BATTERY_NORM, 1 / (c.HEIGHT_MAX - 1), seen],
                               rtol=1e-6)


@pytest.mark.parametrize("shield", [False, True])
def test_invariants_random_episodes(shield):
    env = make(shield=shield)
    for ep in range(40):
        obs, info = env.reset(seed=ep)
        battery0 = env.battery0
        cov = _check_invariants(env, info, 0.0)
        assert info["success"] is False and info["fail_reason"] is None and info["stage"] == 9
        assert info["new_free"] == (env.state().known == c.K_FREE).sum()
        pol = random_policy(ep)
        total, n_steps = 0.0, 0
        while True:
            mask = env.action_masks()
            assert mask.any()
            s = env.state()
            assert (mask[:c.N_MOVES] <= _move_mask_from_known(s)).all()
            if not shield:
                assert (mask[:c.N_MOVES] == _move_mask_from_known(s)).all()
            act = pol(obs, mask, s)
            obs, r, term, trunc, info = env.step(act)
            n_steps += 1
            total += r
            assert trunc is False
            assert env.observation_space.contains(obs)
            cov = _check_invariants(env, info, cov)
            if term:
                break
            assert info["success"] is False and info["fail_reason"] is None
        assert n_steps <= battery0 + 1
        eff = info["coverage"] if info["success"] else 0.0
        assert total == pytest.approx(c.R_REVEAL * eff, abs=1e-9)
        if shield:
            assert info["success"]


def test_landing():
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 10})
    cov0 = env.coverage0
    assert env.action_masks()[c.A_LAND]
    env.step(3)
    assert not env.action_masks()[c.A_LAND]
    env.step(2)
    _, r, term, trunc, info = env.step(c.A_LAND)
    assert term and not trunc and info["success"] and info["fail_reason"] is None and info["new_free"] == 0
    assert r == pytest.approx(c.R_REVEAL * cov0)


def test_battery_out():
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 3})
    total = 0.0
    for a in (3, 3, 3):
        _, r, term, _, info = env.step(a)
        total += r
    assert term and not info["success"] and info["fail_reason"] == c.FAIL_BATTERY_OUT
    assert total == pytest.approx(0.0, abs=1e-9)
    assert info["new_free"] >= 0


def test_empty_battery_at_start_only_lands():
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 2})
    env.step(3)
    _, _, term, _, info = env.step(2)
    assert not term and info["battery"] == 0
    assert env.action_masks().tolist() == [False] * c.N_MOVES + [True]
    _, _, term, _, info = env.step(c.A_LAND)
    assert term and info["success"]


def test_masked_action_raises():
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 5})
    with pytest.raises(ValueError):
        env.step(0)  # y - 1 is outside
    with pytest.raises(ValueError):
        env.step(5)  # below the floor
    env.step(3)
    with pytest.raises(ValueError):
        env.step(c.A_LAND)


def test_options_and_seeded_sampler():
    env = make()
    env.reset(options={"building": OTHER, "battery": 17, "stage": 2})
    assert env.building is OTHER and env.battery0 == 17 and env.state().pos == OTHER.start
    env.reset(options={"building": OTHER, "battery": 17})
    assert env.stage is None
    env.reset(seed=5)
    b1, bat1 = env.building, env.battery0
    env.reset(seed=5)
    assert env.building is b1 and env.battery0 == bat1


def test_info_reset_values():
    env = DroneExploreEnv()
    _, info = env.reset(options={"building": FIX, "battery": 12})
    assert info["battery"] == 12 and info["dist_home"] == 0 and info["steps"] == 0
    assert info["coverage"] == pytest.approx(info["new_free"] / FIX.n_reachable)


def test_measurement_overrides():
    env = DroneExploreEnv(sensor_radius=4, height_max=8)
    obs, _ = env.reset(options={"building": FIX, "battery": 10})
    assert obs["map"].shape == (24, c.VIEW, c.VIEW) and env.observation_space["map"].shape == (24, c.VIEW, c.VIEW)
    seen = np.argwhere(env.state().known != c.K_UNKNOWN)
    assert ((seen ** 2).sum(axis=1) <= 16).all()
    assert ((seen ** 2).sum(axis=1) > 9).any()
    assert obs["vec"][6] == 0
    env.step(4)
    obs, *_ = env.step(4)
    assert obs["vec"][1] == pytest.approx(-2 / 8) and obs["vec"][6] == pytest.approx(2 / 7)
    with pytest.raises(ValueError):
        DroneExploreEnv(height_max=3).reset(options={"building": FIX, "battery": 10})


def test_state_not_copied():
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 10})
    s1 = env.state()
    env.step(3)
    assert np.shares_memory(s1.known, env.state().known)
    assert env.state().known is not None and s1.reveal_step is env.state().reveal_step


def test_run_episode_with_real_env():
    env = DroneExploreEnv()
    tr = run_episode(env, random_policy(0), FIX, 25)
    assert len(tr.cells) == len(tr.coverage) == len(tr.battery)
    eff = tr.coverage[-1] if tr.success else 0.0
    assert sum(tr.rewards) == pytest.approx(c.R_REVEAL * eff, abs=1e-9)


def test_set_stage_pickles():
    env = make()
    env.set_stage(3, c.MIX_PREV)
    assert env.sampler.k == 3 and env.sampler.mix_prev == c.MIX_PREV
    env.set_stage(1, c.MIX_PREV)
    assert env.sampler.mix_prev == 0.0
    assert pickle.loads(pickle.dumps(env.sampler)).k == 1


def test_stage_sampler():
    from drone_rl.env import StageSampler

    s = StageSampler(2, mix_prev=0.5)
    rng = np.random.default_rng(0)
    ref = np.random.default_rng(0)
    stages = []
    for _ in range(120):
        b, bat, k = s(rng)
        mixed = ref.random() < 0.5
        seed = int(ref.integers(*c.TRAIN_SEED_RANGE))
        lo, hi = c.stage(k)["levels"]
        level = ref.uniform(lo, hi)
        assert k == (1 if mixed else 2) and b.seed == seed
        assert c.TRAIN_SEED_RANGE[0] <= b.seed < c.TRAIN_SEED_RANGE[1] and lo <= level <= hi
        assert bat == c.battery_for(b, level) and b.size == c.stage(k)["size"]
        stages.append(k)
    assert 0.35 < stages.count(1) / len(stages) < 0.65
    s1 = StageSampler(1, mix_prev=0.9)
    assert all(s1(rng)[2] == 1 for _ in range(10))
    assert pickle.loads(pickle.dumps(s)).mix_prev == 0.5
    env = DroneExploreEnv(StageSampler(2))
    _, info = env.reset(seed=1)
    assert info["stage"] == 2 and env.building.size == 16
    env = DroneExploreEnv()  # default sampler is StageSampler(2)
    _, info = env.reset(seed=1)
    assert info["stage"] == 2


@pytest.mark.parametrize("k", [2, 3])
def test_invariants_on_stage_buildings(k):
    from drone_rl.env import StageSampler

    env = DroneExploreEnv(StageSampler(k))
    for ep in range(3):
        obs, info = env.reset(seed=ep)
        cov = _check_invariants(env, info, 0.0)
        pol = random_policy(ep)
        total = 0.0
        while True:
            mask = env.action_masks()
            assert mask.any()
            obs, r, term, _, info = env.step(pol(obs, mask, env.state()))
            total += r
            cov = _check_invariants(env, info, cov)
            if term:
                break
        assert total == pytest.approx(c.R_REVEAL * (info["coverage"] if info["success"] else 0.0), abs=1e-9)


def _roll_rewards(env, building, battery, seed):
    obs, _ = env.reset(options={"building": building, "battery": battery})
    pol = random_policy(seed)
    out = []
    while True:
        obs, r, term, _, info = env.step(pol(obs, env.action_masks(), env.state()))
        out.append(r)
        if term:
            return out, info


def test_reward_variants_default_is_contract():
    for seed in range(20):
        a, ia = _roll_rewards(DroneExploreEnv(), FIX, 15, seed)
        b, ib = _roll_rewards(DroneExploreEnv(landing_bonus=0.0, outage_keep=0.0), FIX, 15, seed)
        assert a == b and ia == ib  # bit for bit


def test_landing_bonus_and_outage_keep():
    env = DroneExploreEnv(landing_bonus=2.5)
    env.reset(options={"building": FIX, "battery": 10})
    _, r, *_ = env.step(c.A_LAND)
    assert r == pytest.approx(c.R_REVEAL * env.coverage0 + 2.5)
    for keep in (0.25, 0.5):
        env = DroneExploreEnv(outage_keep=keep)
        env.reset(options={"building": FIX, "battery": 3})
        total, acc = 0.0, 0.0
        for a in (3, 3, 3):
            _, r, term, _, info = env.step(a)
            total += r
        assert term and info["fail_reason"] == c.FAIL_BATTERY_OUT
        assert total == pytest.approx(keep * env.acc, abs=1e-9) and env.acc > 0


def test_stage_levels_override():
    from drone_rl.env import StageSampler

    base, over = StageSampler(2, 0.0), StageSampler(2, 0.0, levels={2: (0.125, 0.75)})
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(20):
        b1, bat1, _ = base(r1)
        b2, bat2, _ = over(r2)
        assert b1.seed == b2.seed  # same draws, only the level interval differs
        assert c.battery_for(b2, 0.125) <= bat2 <= c.battery_for(b2, 0.75)
    ref, dflt = StageSampler(2, 0.2), StageSampler(2, 0.2, levels=None)  # default: behaviour unchanged
    ra, rb = np.random.default_rng(5), np.random.default_rng(5)
    for _ in range(20):
        x, y = ref(ra), dflt(rb)
        assert x[0].seed == y[0].seed and x[1:] == y[1:]
    assert StageSampler(2, levels={2: (0.1, 0.2)}).levels == {2: (0.1, 0.2)}
    env = DroneExploreEnv(stage_levels={2: (0.125, 0.75)})
    env.set_stage(2, c.MIX_PREV)
    assert env.sampler.levels == {2: (0.125, 0.75)} and env.sampler.mix_prev == c.MIX_PREV
    assert pickle.loads(pickle.dumps(env.sampler)).levels == {2: (0.125, 0.75)}
