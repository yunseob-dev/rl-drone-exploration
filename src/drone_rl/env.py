"""DroneExploreEnv: battery-limited exploration of an unknown 3D building.

Contract: docs/dev/02-contracts.md, sections 7 and 8 (the order inside step is part of the contract). The sensor
is a LiDAR-like line-of-sight computation on the voxel grid (simulated). An episode's rewards sum to
R_REVEAL * effective coverage: R_REVEAL * coverage when the drone lands, 0 when the battery runs out elsewhere.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import contract as c
from .homing import HomeField
from .sensor import ray_table, reveal

__all__ = ["DroneExploreEnv", "StageSampler"]

_HALF = c.VIEW // 2  # the drone sits at (_HALF, _HALF) of the map patch
_OUTSIDE = 3  # value of the padding around the drone's map: outside the building, every channel is 0


class StageSampler:
    """sampler(rng) -> (Building, battery, stage) for curriculum stage k, mixing stage k - 1 with mix_prev.

    Draw order (section 7): mix coin (only when k > 1), seed, level (uniform is always called), battery.
    A plain class so that SubprocVecEnv can pickle it.
    """

    def __init__(self, k: int, mix_prev: float = 0.0, levels: dict | None = None):
        """levels: per-run override of a stage's battery interval, {stage: (low, high)} (EXP-04; contract.STAGES
        is untouched). Stages not in the dict keep contract.stage(k)["levels"]."""
        c.stage(k)  # raises KeyError for an unknown stage
        self.k = int(k)
        self.mix_prev = float(mix_prev)
        self.levels = {int(s): (float(lo), float(hi)) for s, (lo, hi) in (levels or {}).items()}

    def __call__(self, rng: np.random.Generator):
        from .building import stage_building  # late: keeps env importable without the generator's cost

        k = self.k
        if k > 1 and rng.random() < self.mix_prev:
            k -= 1
        seed = int(rng.integers(*c.TRAIN_SEED_RANGE))
        lo, hi = self.levels.get(k, c.stage(k)["levels"])
        level = float(rng.uniform(lo, hi))
        building = stage_building(k, seed)
        return building, c.battery_for(building, level), k


class DroneExploreEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sampler=None, *, shield: bool = False, sensor_radius: int | None = None,
                 height_max: int | None = None, landing_bonus: float = 0.0, outage_keep: float = 0.0,
                 stage_levels: dict | None = None):
        """landing_bonus and outage_keep are training-only reward variants (decision 22); the defaults are the
        contract's reward exactly: landing pays R_REVEAL * coverage0 + landing_bonus, and a battery outage takes back
        (1 - outage_keep) of the accumulated reward. stage_levels is the per-run battery-interval override handed
        to every StageSampler this env builds (default sampler and set_stage)."""
        super().__init__()
        self.landing_bonus = float(landing_bonus)
        self.outage_keep = float(outage_keep)
        self.stage_levels = stage_levels
        self.sampler = sampler if sampler is not None else StageSampler(2, levels=stage_levels)
        self.shield = bool(shield)
        self.sensor_radius = c.SENSOR_RADIUS if sensor_radius is None else int(sensor_radius)
        self.height_max = c.HEIGHT_MAX if height_max is None else int(height_max)
        self.table = ray_table(self.sensor_radius)
        self.action_space = spaces.Discrete(c.N_ACTIONS)
        self.observation_space = spaces.Dict({
            "map": spaces.Box(0, 1, (3 * self.height_max, c.VIEW, c.VIEW), np.uint8),
            "vec": spaces.Box(-np.inf, np.inf, (c.VEC_DIM,), np.float32),
        })
        self._home = HomeField()
        self.building: c.Building | None = None
        self._done = True

    # --- curriculum

    def set_stage(self, k: int, mix_prev: float = c.MIX_PREV) -> None:
        """From the next reset on, draw buildings from StageSampler(k, mix_prev); stage 1 never mixes."""
        self.sampler = StageSampler(k, mix_prev if k > 1 else 0.0, levels=self.stage_levels)

    # --- gymnasium API

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "building" in options:
            building, battery, stage_k = options["building"], int(options["battery"]), options.get("stage")
        else:
            building, battery, stage_k = self.sampler(self.np_random)
        if building.height > self.height_max:
            raise ValueError(f"building height {building.height} exceeds height_max {self.height_max}")
        self.building = building
        self.grid = building.grid
        self.start = building.start
        self.stage = None if stage_k is None else int(stage_k)
        self.battery0 = self.battery = int(battery)
        self.pos = building.start
        self.steps = 0
        self.acc = 0.0
        d_, h, w = building.grid.shape
        # known is a view into a padded array, so the map patch is a plain slice (no bounds checks)
        self._kpad = np.full((d_, h + 2 * _HALF, w + 2 * _HALF), _OUTSIDE, dtype=np.uint8)
        self.known = self._kpad[:, _HALF:_HALF + h, _HALF:_HALF + w]
        self.known[...] = c.K_UNKNOWN
        self.reveal_step = np.full(building.grid.shape, -1, dtype=np.int32)
        new = reveal(self.grid, self.known, self.reveal_step, self.pos, 0, self.table)
        self.n_free = len(new)
        self._home.reset(self.known, self.start)
        self.coverage0 = self.n_free / building.n_reachable
        self._done = False
        return self._obs(), self._info(False, None, len(new))

    def step(self, action):
        if self._done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        action = int(action)
        if not (0 <= action < c.N_ACTIONS) or not self.action_masks()[action]:
            raise ValueError(f"action {action} is masked")
        if action == c.A_LAND:
            self._done = True
            return (self._obs(), c.R_REVEAL * self.coverage0 + self.landing_bonus, True, False,
                    self._info(True, None, 0))
        self.pos = c.neighbor(self.pos, action)
        self.battery -= 1
        self.steps += 1
        new = reveal(self.grid, self.known, self.reveal_step, self.pos, self.steps, self.table)
        n = len(new)
        if n > 0:
            self._home.update(self.known, new)
            self.n_free += n
        reward = c.R_REVEAL * n / self.building.n_reachable
        self.acc += reward
        if self.battery == 0 and self.pos != self.start:
            self._done = True
            take_back = self.acc if self.outage_keep == 0.0 else (1.0 - self.outage_keep) * self.acc
            return self._obs(), reward - take_back, True, False, self._info(False, c.FAIL_BATTERY_OUT, n)
        return self._obs(), reward, False, False, self._info(False, None, n)

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(c.N_ACTIONS, dtype=bool)
        if self.battery > 0:
            d_, h, w = self.grid.shape
            dist = self._home.dist
            for a in range(c.N_MOVES):
                z, y, x = c.neighbor(self.pos, a)
                if 0 <= z < d_ and 0 <= y < h and 0 <= x < w and self.grid[z, y, x] == c.FREE:
                    mask[a] = not self.shield or 0 <= dist[z, y, x] <= self.battery - 1
        mask[c.A_LAND] = self.pos == self.start
        return mask

    def state(self) -> c.ExploreState:
        return c.ExploreState(self.known, self.reveal_step, self._home.dist, self.pos, self.start, self.battery,
                              self.battery0, self.steps)

    # --- observation and info

    def _obs(self) -> dict:
        z, y, x = self.pos
        d_ = self.grid.shape[0]
        patch = self._kpad[:, y:y + c.VIEW, x:x + c.VIEW]
        m = np.zeros((3 * self.height_max, c.VIEW, c.VIEW), dtype=np.uint8)
        m[0:3 * d_:3] = patch == c.K_FREE
        m[1:3 * d_:3] = patch == c.K_BLOCKED
        m[2:3 * d_:3] = patch == c.K_UNKNOWN
        dh = int(self._home.dist[self.pos])
        sz, sy, sx = self.start
        vec = np.array([
            self.battery / c.BATTERY_NORM,
            (sz - z) / self.height_max,
            (sy - y) / c.SIZE_MAX,
            (sx - x) / c.SIZE_MAX,
            dh / c.BATTERY_NORM,
            (self.battery - dh) / c.BATTERY_NORM,
            z / (self.height_max - 1),
            np.count_nonzero(self.known != c.K_UNKNOWN) / self.known.size,
        ], dtype=np.float32)
        return {"map": m, "vec": vec}

    def _info(self, success: bool, fail_reason, new_free: int) -> dict:
        return {"success": success, "fail_reason": fail_reason, "coverage": self.n_free / self.building.n_reachable,
                "battery": self.battery, "dist_home": int(self._home.dist[self.pos]), "new_free": int(new_free),
                "steps": self.steps, "stage": self.stage}
