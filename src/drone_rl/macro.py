"""High-level actions (decision 24, docs/dev/02-contracts.md section 12b).

The policy no longer moves one cell at a time. At each decision it picks one of up to CAND_K frontier candidates or
A_RETURN; MacroController turns that choice into primitive actions 0-6 of DroneExploreEnv. The environment, the
reward, termination, battery and the records (primitive actions) are unchanged. HighLevelEnv (training) and
HLPolicy (evaluation, recording, scenes) share MacroController, so both produce the same primitive episode.

Candidates, features and the mask come from frontier.py (dev2). Until those land, local stand-ins with the same
signatures and the same rules (section 12b) are used; the import below prefers dev2's versions.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import contract as c
from .env import DroneExploreEnv
from .frontier import distances, first_step, frontier_cells, gain_scores, home_step, los_gain_scores
from .sensor import ray_table

__all__ = ["Candidates", "HLPolicy", "HighLevelEnv", "MacroController", "candidates", "hl_features", "hl_mask"]


# --- Candidates, features, mask: dev2's frontier.py when available, else stand-ins written to section 12b.

@dataclass(frozen=True)
class _Candidates:
    cells: np.ndarray  # (n, 3) int, n <= CAND_K, ranked
    p: np.ndarray  # (n,) moves from the drone (passable(known))
    h: np.ndarray  # (n,) moves to the start (state.dist_home)
    los_gain: np.ndarray  # (n,) numerator of gainlos
    ball_gain: np.ndarray  # (n,) numerator of gain


def _candidates(state: c.ExploreState, *, k: int = c.CAND_K, table=None, radius=None, shield: bool = False):
    radius = c.SENSOR_RADIUS if radius is None else int(radius)
    table = ray_table(radius) if table is None else table
    cells = frontier_cells(state.known)
    empty = _Candidates(np.zeros((0, 3), dtype=np.int64), *(np.zeros(0, dtype=np.int64) for _ in range(4)))
    if len(cells) == 0:
        return empty
    p = distances(c.passable(state.known), state.pos)[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
    h = state.dist_home[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
    keep = (p >= 1) & (h >= 0) & (p <= state.battery)
    if shield:
        keep &= p + h <= state.battery
    cells, p, h = cells[keep], p[keep], h[keep]
    if len(cells) == 0:
        return empty
    los = los_gain_scores(state.known, cells, table)
    ball = gain_scores(state.known, cells, table.radius)
    order = sorted(range(len(cells)), key=lambda i: (-Fraction(int(los[i]), int(p[i])), int(p[i]),
                                                       tuple(int(v) for v in cells[i])))[:k]
    order = np.array(order, dtype=np.int64)
    return _Candidates(cells[order], p[order], h[order], los[order], ball[order])


def _hl_features(cand, state: c.ExploreState) -> np.ndarray:
    f = np.zeros((c.CAND_K, c.CAND_FEATS), dtype=np.float32)
    n = len(cand.cells)
    if n:
        p = cand.p.astype(np.float64)
        h = cand.h.astype(np.float64)
        z, y, x = state.pos
        f[:n, 0] = 1.0
        f[:n, 1] = p / c.BATTERY_NORM
        f[:n, 2] = h / c.BATTERY_NORM
        f[:n, 3] = (state.battery - p - h) / c.BATTERY_NORM
        f[:n, 4] = cand.los_gain / c.GAIN_NORM
        f[:n, 5] = cand.ball_gain / c.GAIN_NORM
        f[:n, 6] = (cand.los_gain / p) / c.GAIN_NORM
        f[:n, 7] = (cand.cells[:, 0] - z) / c.HEIGHT_MAX
        f[:n, 8] = (cand.cells[:, 1] - y) / c.SIZE_MAX
        f[:n, 9] = (cand.cells[:, 2] - x) / c.SIZE_MAX
    return f.ravel()


def _hl_mask(cand) -> np.ndarray:
    m = np.zeros(c.HL_N_ACTIONS, dtype=bool)
    m[: len(cand.cells)] = True
    m[c.A_RETURN] = True
    return m


try:  # dev2's implementation (frontier.py) is the reference once merged
    from .frontier import Candidates, candidates, hl_features, hl_mask  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - only before dev2's merge
    Candidates, candidates, hl_features, hl_mask = _Candidates, _candidates, _hl_features, _hl_mask


def hl_observation(cand, state: c.ExploreState, vec: np.ndarray) -> np.ndarray:
    """concat(hl_features(cand, state), vec): the (HL_OBS_DIM,) observation of a decision."""
    return np.concatenate([hl_features(cand, state), np.asarray(vec, dtype=np.float32)]).astype(np.float32)


def _is_frontier(known: np.ndarray, cell) -> bool:
    if known[cell] != c.K_FREE:
        return False
    for d in range(c.N_MOVES):
        n = c.neighbor(cell, d)
        if c.in_bounds(known, n) and known[n] == c.K_UNKNOWN:
            return True
    return False


class MacroController:
    """Turns one high-level action into primitive actions (section 12b, "매크로 규칙")."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.mode: str | None = None  # None | "cand" | "return"
        self.target: c.Cell3 | None = None

    def needs_decision(self, state: c.ExploreState) -> bool:
        if self.mode is None:
            return True
        if self.mode == "return":
            return False  # a return is never reconsidered
        if state.battery == 0:
            return True  # on the start cell with an empty battery only landing is legal (A_RETURN lands)
        return state.pos == self.target or not _is_frontier(state.known, self.target)

    def start(self, hl_action: int, cand) -> None:
        a = int(hl_action)
        if a == c.A_RETURN:
            self.mode, self.target = "return", None
        elif 0 <= a < len(cand.cells):
            self.mode, self.target = "cand", tuple(int(v) for v in cand.cells[a])
        else:
            raise ValueError(f"high-level action {a} has no candidate")

    def next_action(self, state: c.ExploreState) -> int:
        if self.mode == "return":
            return home_step(state, state.dist_home)
        if self.mode == "cand":
            return first_step(c.passable(state.known), state.pos, self.target)
        raise RuntimeError("no macro in progress")


class HighLevelEnv(gym.Env):
    """DroneExploreEnv driven by high-level actions. Arguments are those of DroneExploreEnv.

    step(a) starts the macro and runs primitive steps until a new decision is needed or the episode ends. The
    reward is the sum of the primitive rewards in between; info is the last primitive info plus "macro_len"
    (primitive steps taken). With no candidate only A_RETURN is legal. A masked action raises ValueError.
    """

    metadata = {"render_modes": []}

    def __init__(self, sampler=None, **env_kwargs):
        super().__init__()
        self.base = DroneExploreEnv(sampler, **env_kwargs)
        self.shield = self.base.shield
        self.table = self.base.table
        self.macro = MacroController()
        self.action_space = spaces.Discrete(c.HL_N_ACTIONS)
        self.observation_space = spaces.Box(-np.inf, np.inf, (c.HL_OBS_DIM,), np.float32)
        self.cand = None
        self._vec = None

    def set_stage(self, k: int, mix_prev: float = c.MIX_PREV) -> None:
        self.base.set_stage(k, mix_prev)

    def state(self) -> c.ExploreState:
        return self.base.state()

    def _decide_obs(self) -> np.ndarray:
        st = self.base.state()
        self.cand = candidates(st, table=self.table, shield=self.shield)
        return hl_observation(self.cand, st, self._vec)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.base.reset(seed=seed, options=options)
        self.macro.reset()
        self._vec = obs["vec"]
        return self._decide_obs(), info

    def action_masks(self) -> np.ndarray:
        return hl_mask(self.cand)

    def step(self, action):
        a = int(action)
        if not (0 <= a < c.HL_N_ACTIONS) or not self.action_masks()[a]:
            raise ValueError(f"high-level action {a} is masked")
        self.macro.start(a, self.cand)
        total, n = 0.0, 0
        while True:
            obs, r, term, trunc, info = self.base.step(self.macro.next_action(self.base.state()))
            total += r
            n += 1
            self._vec = obs["vec"]
            if term or trunc or self.macro.needs_decision(self.base.state()):
                break
        info = {**info, "macro_len": n}
        return self._decide_obs(), total, term, trunc, info


class HLPolicy:
    """contract.Policy over primitive actions, driven by a high-level model (evaluation, records, scenes).

    The macro is cleared when state.steps == 0, so nothing is carried between episodes. The primitive mask it is
    given is only used to check that the chosen primitive action is legal.
    """

    needs_truth = False

    def __init__(self, model, *, deterministic: bool = True, shield: bool = False, sensor_radius: int | None = None):
        self.model = model
        self.deterministic = bool(deterministic)
        self.shield = bool(shield)
        self.table = ray_table(c.SENSOR_RADIUS if sensor_radius is None else int(sensor_radius))
        self.macro = MacroController()

    def __call__(self, obs, mask, state: c.ExploreState) -> int:
        if state.steps == 0:
            self.macro.reset()  # first call of an episode (the first action either moves or lands)
        if self.macro.needs_decision(state):
            cand = candidates(state, table=self.table, shield=self.shield)
            hl_obs = hl_observation(cand, state, obs["vec"])
            a, _ = self.model.predict(hl_obs, action_masks=hl_mask(cand), deterministic=self.deterministic)
            self.macro.start(int(a), cand)
        act = self.macro.next_action(state)
        if not mask[act]:
            raise RuntimeError(f"macro produced masked primitive action {act}")
        return int(act)
