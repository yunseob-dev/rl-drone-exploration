"""rollout.run_episode / replay against a tiny environment that follows docs/dev/02-contracts.md, section 8."""
import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import rollout


class FakeEnv:
    """Contract-following stand-in: the sensor only sees the drone's cell and its 6 neighbours."""

    def reset(self, *, seed=None, options=None):
        self.b, self.battery0 = options["building"], int(options["battery"])
        self.battery, self.pos, self.steps, self.acc = self.battery0, self.b.start, 0, 0.0
        self.known = np.full(self.b.grid.shape, c.K_UNKNOWN, dtype=np.uint8)
        self.reveal_step = np.full(self.b.grid.shape, -1, dtype=np.int32)
        self._sense()
        self.coverage0 = self._coverage()
        return {}, self._info(True, None, 0)

    def _sense(self) -> int:
        new_free = 0
        for cell in [self.pos] + [c.neighbor(self.pos, d) for d in range(c.N_MOVES)]:
            if c.in_bounds(self.b.grid, cell) and self.known[cell] == c.K_UNKNOWN:
                free = self.b.grid[cell] == c.FREE
                self.known[cell] = c.K_FREE if free else c.K_BLOCKED
                self.reveal_step[cell] = self.steps
                new_free += int(free)
        return new_free

    def _coverage(self) -> float:
        return int((self.known == c.K_FREE).sum()) / self.b.n_reachable

    def _dist(self) -> np.ndarray:
        return c.bfs_distances3(c.passable(self.known), self.b.start)

    def _info(self, success, fail, new_free) -> dict:
        return {"success": success, "fail_reason": fail, "coverage": self._coverage(), "battery": self.battery,
                "dist_home": int(self._dist()[self.pos]), "new_free": new_free, "steps": self.steps}

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(c.N_ACTIONS, dtype=bool)
        if self.battery > 0:
            for d in range(c.N_MOVES):
                n = c.neighbor(self.pos, d)
                mask[d] = c.in_bounds(self.b.grid, n) and self.b.grid[n] == c.FREE
        mask[c.A_LAND] = self.pos == self.b.start
        return mask

    def state(self) -> c.ExploreState:
        return c.ExploreState(self.known, self.reveal_step, self._dist(), self.pos, self.b.start, self.battery,
                              self.battery0, self.steps)

    def step(self, action):
        if not self.action_masks()[action]:
            raise ValueError("masked action")
        if action == c.A_LAND:
            return {}, c.R_REVEAL * self.coverage0, True, False, self._info(True, None, 0)
        self.pos = c.neighbor(self.pos, action)
        self.battery -= 1
        self.steps += 1
        new_free = self._sense()
        reward = c.R_REVEAL * new_free / self.b.n_reachable
        self.acc += reward
        if self.battery == 0 and self.pos != self.b.start:
            return {}, reward - self.acc, True, False, self._info(False, c.FAIL_BATTERY_OUT, new_free)
        return {}, reward, False, False, self._info(False, None, new_free)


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
