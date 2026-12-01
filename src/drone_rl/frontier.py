"""Rule-based exploration baselines (docs/dev/02-contracts.md, section 10). Owned by dev2.

Every method is a Policy, policy(obs, mask, state) -> action, built by evaluate.make_policy. All of them keep the
common return rule, so they always come back:

1. each method proposes candidate cells c; only those with P[c] >= 1, H[c] >= 0 and P[c] + H[c] <= battery stay,
2. with no candidate left the drone heads home (lands on the start cell, else steps to a neighbour whose H is one
   less, lowest direction number first),
3. otherwise the best-scoring c* is chosen and the first move of a shortest path to it is taken.

H is the return distance, P the distance from the drone, both over the drone's own map (passable(known)); only
"oracle" reads the true grid. Ties: higher score, then smaller P, then smaller (z, y, x); fractional scores are
compared by integer cross products. The first move goes to a neighbour n with T[n] == T[pos] - 1 where
T = distances from c*, lowest direction number first.

No policy keeps state between steps or episodes: the target is chosen again at every step.
"""
from __future__ import annotations

import numpy as np

from .contract import (
    A_LAND, K_FREE, K_UNKNOWN, N_MOVES, SENSOR_RADIUS, Cell3, ExploreState, bfs_distances3, in_bounds, neighbor,
    passable,
)

__all__ = [
    "GainFrontier", "NearestFrontier", "RandomPolicy", "ball_offsets", "first_step", "frontier_cells", "gain_scores",
    "home_step", "make_frontier_policy", "pick_best",
]


def frontier_cells(known: np.ndarray) -> np.ndarray:
    """K_FREE cells with a K_UNKNOWN 6-neighbour inside the building, as (M, 3) int in (z, y, x) order."""
    known = np.asarray(known)
    unknown = known == K_UNKNOWN
    near = np.zeros_like(unknown)
    near[1:] |= unknown[:-1]
    near[:-1] |= unknown[1:]
    near[:, 1:] |= unknown[:, :-1]
    near[:, :-1] |= unknown[:, 1:]
    near[:, :, 1:] |= unknown[:, :, :-1]
    near[:, :, :-1] |= unknown[:, :, 1:]
    return np.argwhere((known == K_FREE) & near).astype(np.int64)


def ball_offsets(radius: int) -> np.ndarray:
    """(N, 3) offsets with dz^2 + dy^2 + dx^2 <= radius^2 (the sensor's ball, section 5), in (dz, dy, dx) order."""
    r = int(radius)
    if r < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1].reshape(3, -1).T
    return g[(g ** 2).sum(axis=1) <= r * r].astype(np.int64)


def gain_scores(known: np.ndarray, cells: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """For each cell, the number of K_UNKNOWN cells inside the building within `offsets` of it (occlusion ignored)."""
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
    if len(cells) == 0:
        return np.zeros(0, dtype=np.int64)
    r = int(np.abs(offsets).max()) if len(offsets) else 0
    pad = np.pad(np.asarray(known) == K_UNKNOWN, r, constant_values=False)  # outside the building counts as nothing
    idx = cells[:, None, :] + offsets[None, :, :] + r
    return pad[idx[..., 0], idx[..., 1], idx[..., 2]].sum(axis=1).astype(np.int64)


def pick_best(cells: np.ndarray, num: np.ndarray, den: np.ndarray) -> Cell3:
    """The cell with the highest num/den; ties go to smaller den (= P), then smaller (z, y, x).

    Fractions are compared by integer cross products, never by float division. den must be positive. `nearest`
    passes num = -P and den = 1. Cells are expected in (z, y, x) order, so the first best one wins a full tie.
    """
    best = 0
    bn, bd = int(num[0]), int(den[0])
    for i in range(1, len(cells)):
        n, d = int(num[i]), int(den[i])
        lhs, rhs = n * bd, bn * d
        if lhs > rhs or (lhs == rhs and d < bd) or (lhs == rhs and d == bd and tuple(cells[i]) < tuple(cells[best])):
            best, bn, bd = i, n, d
    z, y, x = cells[best]
    return int(z), int(y), int(x)


def first_step(grid: np.ndarray, pos: Cell3, target: Cell3) -> int:
    """Direction of the first move of a shortest path pos -> target over the FREE cells of `grid`.

    T = bfs_distances3(grid, target); the lowest direction d with T[neighbor(pos, d)] == T[pos] - 1.
    """
    t = bfs_distances3(grid, target)
    want = int(t[pos]) - 1
    if want < 0:
        raise ValueError(f"no path from {pos} to {target}")
    for d in range(N_MOVES):
        n = neighbor(pos, d)
        if in_bounds(grid, n) and t[n] == want:
            return d
    raise AssertionError("a reachable target always has a neighbour one step closer")


def home_step(state: ExploreState, home: np.ndarray) -> int:
    """Common return rule, step 2: land on the start cell, else move to the neighbour with H one less."""
    pos = state.pos
    if pos == state.start:
        return A_LAND
    want = int(home[pos]) - 1
    for d in range(N_MOVES):
        n = neighbor(pos, d)
        if in_bounds(home, n) and home[n] == want:
            return d
    raise AssertionError(f"no neighbour of {pos} is closer to home (H[pos] = {home[pos]})")


class _Frontier:
    """Shared step for the frontier methods: P over the drone's map, filter, score, first move."""

    needs_truth = False

    def __init__(self, sensor_radius: int | None = None):
        self.radius = SENSOR_RADIUS if sensor_radius is None else int(sensor_radius)

    def score(self, known: np.ndarray, cells: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def __call__(self, obs, mask, state: ExploreState) -> int:
        grid = passable(state.known)
        home = state.dist_home
        cells = frontier_cells(state.known)
        if len(cells):
            p_all = bfs_distances3(grid, state.pos)
            p = p_all[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
            h = home[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
            keep = (p >= 1) & (h >= 0) & (p + h <= int(state.battery))
            cells, p = cells[keep], p[keep]
        if len(cells) == 0:
            return home_step(state, home)
        num, den = self.score(state.known, cells, p)
        return first_step(grid, state.pos, pick_best(cells, num, den))


class NearestFrontier(_Frontier):
    """`nearest`: the closest frontier cell (score -P)."""

    def score(self, known, cells, p):
        return -p, np.ones_like(p)


class GainFrontier(_Frontier):
    """`gain` (los=False): unknown cells in the sensor ball of c, divided by P[c]. Occlusion is ignored.

    `gainlos` (los=True) needs sensor.ray_table and waits for sensor.py (dev1) to be merged.
    """

    def __init__(self, sensor_radius: int | None = None, *, los: bool = False):
        super().__init__(sensor_radius)
        if los:
            raise NotImplementedError("gainlos waits for sensor.py (dev1, task 1-1) to be merged")
        self.los = los
        self.offsets = ball_offsets(self.radius)

    def score(self, known, cells, p):
        return gain_scores(known, cells, self.offsets), p


class RandomPolicy:
    """`random`: a uniformly drawn legal neighbour that still leaves enough battery to come home.

    Candidates are the directions d with mask[d], H[n] >= 0 and 1 + H[n] <= battery for n = neighbor(pos, d), in
    direction order; one is drawn with rng.integers. With none, the common return rule applies. The generator
    comes from the seed alone (evaluate builds a new policy per episode).
    """

    needs_truth = False

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs, mask, state: ExploreState) -> int:
        home = state.dist_home
        cands = []
        for d in range(N_MOVES):
            n = neighbor(state.pos, d)
            if mask[d] and in_bounds(home, n) and home[n] >= 0 and 1 + int(home[n]) <= int(state.battery):
                cands.append(d)
        if not cands:
            return home_step(state, home)
        return int(cands[self.rng.integers(len(cands))])


def make_frontier_policy(method: str, seed: int = 0, *, sensor_radius: int | None = None):
    """Build one rule-based method by name. evaluate.make_policy is the public entry point."""
    if method == "random":
        return RandomPolicy(seed)
    if method == "nearest":
        return NearestFrontier(sensor_radius)
    if method == "gain":
        return GainFrontier(sensor_radius)
    if method == "gainlos":
        return GainFrontier(sensor_radius, los=True)
    if method == "oracle":
        raise NotImplementedError("oracle waits for sensor.py (dev1, task 1-1) to be merged")
    raise ValueError(f"unknown rule-based method {method!r}")
