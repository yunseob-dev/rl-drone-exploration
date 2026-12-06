"""A tiny stand-in for DroneExploreEnv. Owned by the orchestrator session (drone-orch).

For tests written before env.py is merged (dev2, dev3, and the orchestrator's own rollout tests). It follows
docs/dev/02-contracts.md, section 8, with one simplification: the sensor sees only the drone's cell and its 6
neighbours. The two properties the return guarantee of section 10 rests on still hold: every revealed free cell
is joined to the drone over free cells, and dist_home equals bfs_distances3(passable(known), start).
It has no observation ("obs" is an empty dict) and no observation_space: do not train on it.
"""
from __future__ import annotations

import numpy as np

from . import contract as c


class FakeEnv:
    """reset(options={"building", "battery"}), step, action_masks, state: the parts rollout and policies use."""

    def __init__(self, *, shield: bool = False):
        self.shield = shield

    def reset(self, *, seed=None, options=None):
        if not options or "building" not in options:
            raise ValueError("FakeEnv needs options={'building': ..., 'battery': ...}")
        self.b, self.battery0 = options["building"], int(options["battery"])
        self.battery, self.pos, self.steps, self.acc = self.battery0, self.b.start, 0, 0.0
        self.known = np.full(self.b.grid.shape, c.K_UNKNOWN, dtype=np.uint8)
        self.reveal_step = np.full(self.b.grid.shape, -1, dtype=np.int32)
        new_free = self._sense()
        self.coverage0 = self._coverage()
        return {}, self._info(False, None, new_free)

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
                "dist_home": int(self._dist()[self.pos]), "new_free": new_free, "steps": self.steps,
                "stage": None}

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(c.N_ACTIONS, dtype=bool)
        if self.battery > 0:
            dist = self._dist() if self.shield else None
            for d in range(c.N_MOVES):
                n = c.neighbor(self.pos, d)
                ok = c.in_bounds(self.b.grid, n) and self.b.grid[n] == c.FREE
                if ok and self.shield:
                    ok = 0 <= dist[n] <= self.battery - 1
                mask[d] = ok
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
