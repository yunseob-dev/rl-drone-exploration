"""rollout.run_episode / replay against drone_rl.fake_env.FakeEnv, which follows docs/dev/02-contracts.md, section 8."""
import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import rollout
from drone_rl.fake_env import FakeEnv


def _go_home_policy(turn_at: int):
    """Wander at random for `turn_at` moves, then follow dist_home down to the start and land."""
    rng = np.random.default_rng(turn_at)

    def policy(obs, mask, state) -> int:
        if state.steps < turn_at:
            return int(rng.choice(np.flatnonzero(mask[: c.N_MOVES])))
        if state.pos == state.start:
            return c.A_LAND
        here = state.dist_home[state.pos]
        for d in range(c.N_MOVES):
            n = c.neighbor(state.pos, d)
            if mask[d] and state.dist_home[n] == here - 1:
                return d
        raise AssertionError("no way home")

    return policy


def _check_shape(trace: c.EpisodeTrace) -> None:
    moves = sum(a != c.A_LAND for a in trace.actions)
    assert len(trace.rewards) == len(trace.actions)
    assert len(trace.cells) == len(trace.coverage) == len(trace.battery) == len(trace.dist_home) == moves + 1
    assert trace.cells[0] == trace.building.start and trace.battery[0] == trace.battery0
    assert trace.dist_home[0] == 0
    assert all(b - a >= 0 for a, b in zip(trace.coverage, trace.coverage[1:]))
    assert trace.battery == [trace.battery0 - i for i in range(moves + 1)]


def test_a_returning_episode_sums_to_r_reveal_times_coverage():
    b = c.fixture_building()
    trace = rollout.run_episode(FakeEnv(), _go_home_policy(12), b, 60)
    _check_shape(trace)
    assert trace.success and trace.fail_reason is None and trace.actions[-1] == c.A_LAND
    assert sum(trace.rewards) == pytest.approx(c.R_REVEAL * trace.coverage[-1])
    assert trace.reveal_step[b.start] == 0 and trace.reveal_step.max() <= len(trace.cells) - 1
    assert trace.decide_ms >= 0


def test_running_out_of_battery_away_from_start_sums_to_zero():
    b = c.fixture_building()
    trace = rollout.run_episode(FakeEnv(), lambda obs, mask, state: 3, b, 4)  # four moves along +x
    _check_shape(trace)
    assert not trace.success and trace.fail_reason == c.FAIL_BATTERY_OUT
    assert trace.cells[-1] == (0, 0, 4) and trace.battery[-1] == 0
    assert sum(trace.rewards) == pytest.approx(0.0, abs=1e-12)


def test_same_inputs_give_the_same_episode_and_replay_reproduces_it():
    b = c.fixture_building()
    first = rollout.run_episode(FakeEnv(), rollout.random_policy(7), b, 30)
    again = rollout.run_episode(FakeEnv(), rollout.random_policy(7), b, 30)
    back = rollout.replay(FakeEnv(), b, 30, first.actions)
    for other in (again, back):
        assert other.actions == first.actions and other.cells == first.cells
        assert other.rewards == first.rewards and other.coverage == first.coverage
        assert other.success == first.success and other.fail_reason == first.fail_reason
        assert np.array_equal(other.reveal_step, first.reveal_step)


def test_replay_rejects_actions_that_are_not_one_whole_episode():
    b = c.fixture_building()
    trace = rollout.run_episode(FakeEnv(), _go_home_policy(6), b, 40)
    with pytest.raises(ValueError):
        rollout.replay(FakeEnv(), b, 40, trace.actions[:-1])  # stops before the landing
    with pytest.raises(ValueError):
        rollout.replay(FakeEnv(), b, 40, trace.actions + [c.A_LAND])  # goes on after it


def test_only_a_policy_that_needs_the_truth_is_given_the_building():
    b = c.fixture_building()

    class Oracle:
        needs_truth = True

        def __init__(self):
            self.got = None

        def begin(self, building):
            self.got = building

        def __call__(self, obs, mask, state):
            return c.A_LAND

    class Fair:
        def __init__(self):
            self.got = None

        def begin(self, building):  # present but must not be called without needs_truth
            self.got = building

        def __call__(self, obs, mask, state):
            return c.A_LAND

    oracle, fair = Oracle(), Fair()
    rollout.run_episode(FakeEnv(), oracle, b, 5)
    rollout.run_episode(FakeEnv(), fair, b, 5)
    assert oracle.got is b and fair.got is None


def test_random_policy_only_picks_legal_actions():
    policy = rollout.random_policy(0)
    mask = np.array([False, True, False, False, True, False, False])
    assert {policy({}, mask, None) for _ in range(50)} == {1, 4}


def _as_record(trace: c.EpisodeTrace) -> c.EpisodeRecord:
    return c.EpisodeRecord(
        method="random", run="random", pct=None, family="fixture", seed=-1, size=8, height=4, level=None,
        battery0=trace.battery0, rep=0, sensor_radius=c.SENSOR_RADIUS, success=trace.success,
        fail_reason=trace.fail_reason, steps=len(trace.cells) - 1, coverage=trace.coverage[-1],
        eff_coverage=trace.coverage[-1] if trace.success else 0.0, battery_left=trace.battery[-1],
        n_reachable=trace.building.n_reachable, floor_cells=trace.building.floor_cells,
        home_dist_end=trace.dist_home[-1], returning_at_end=None, neg_margin_step=None, mean_z=0.0,
        decide_ms=0.0, actions=list(trace.actions),
    )


def test_replay_checks_the_record_it_was_given():
    b = c.fixture_building()
    trace = rollout.run_episode(FakeEnv(), _go_home_policy(8), b, 40)
    rec = _as_record(trace)
    rollout.replay(FakeEnv(), b, 40, rec.actions, expect=rec)  # same episode: no error
    with pytest.raises(ValueError):
        rollout.replay(FakeEnv(), b, 40, rec.actions, expect=c.EpisodeRecord(**{**rec.__dict__, "coverage": 0.5}))
    with pytest.raises(ValueError):
        rollout.replay(FakeEnv(), b, 40, rec.actions, expect=c.EpisodeRecord(**{**rec.__dict__, "steps": 1}))


def test_fake_env_reports_reset_as_not_yet_successful_and_shield_keeps_a_way_home():
    b = c.fixture_building()
    env = FakeEnv(shield=True)
    _, info = env.reset(options={"building": b, "battery": 9})
    assert info["success"] is False and info["steps"] == 0 and info["new_free"] > 0 and info["stage"] is None
    for seed in range(20):
        trace = rollout.run_episode(FakeEnv(shield=True), rollout.random_policy(seed), b, 9)
        assert trace.fail_reason != c.FAIL_BATTERY_OUT
