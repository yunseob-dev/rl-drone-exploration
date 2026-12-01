"""Rule-based exploration baselines (docs/dev/02-contracts.md, section 10). Owned by dev2.

Every method is a Policy, policy(obs, mask, state) -> action, built by evaluate.make_policy. All of them keep the
common return rule, so they always come back:

1. each method proposes candidate cells c; only those with P[c] >= 1, H[c] >= 0 and P[c] + H[c] <= battery stay,
2. with no candidate left the drone heads home (lands on the start cell, else steps to a neighbour whose H is one
   less, lowest direction number first),
3. otherwise the best-scoring c* is chosen and the first move of a shortest path to it is taken.

H is the return distance, P the distance from the drone, both over the drone's own map (passable(known)); only
"oracle" reads the true grid. "gainlos" and "oracle" use the sensor's occlusion table (sensor.ray_table /
sensor.visible, the LiDAR-like line-of-sight rule); line of sight is never recomputed here. Ties: higher score, then smaller P, then smaller (z, y, x); fractional scores are
compared by integer cross products. The first move goes to a neighbour n with T[n] == T[pos] - 1 where
T = distances from c*, lowest direction number first.

No policy keeps state between steps or episodes: the target is chosen again at every step.
"""
from __future__ import annotations

import numpy as np

from .contract import (
    A_LAND, FREE, K_BLOCKED, K_FREE, K_UNKNOWN, N_MOVES, SENSOR_RADIUS, Building, Cell3, ExploreState, bfs_distances3,
    in_bounds, neighbor, passable,
)
from .sensor import RayTable, ray_table, visible

__all__ = [
    "GainFrontier", "NearestFrontier", "OraclePolicy", "RandomPolicy", "ball_offsets", "first_step", "frontier_cells",
    "gain_scores", "home_step", "los_gain_scores", "make_frontier_policy", "pick_best",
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


def los_gain_scores(known: np.ndarray, cells: np.ndarray, table: RayTable) -> np.ndarray:
    """For each cell, the number of K_UNKNOWN cells it would see by the sensor's occlusion table (section 5).

    Only K_BLOCKED cells occlude; unknown cells are taken as see-through. This is the table of sensor.ray_table
    (the LiDAR-like line-of-sight rule) applied to every cell at once; no line of sight is computed here.
    """
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
    m, n_off = len(cells), len(table.offsets)
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    known = np.asarray(known)
    r = table.radius
    blocked = np.pad(known == K_BLOCKED, r, constant_values=False).ravel()
    unknown = np.pad(known == K_UNKNOWN, r, constant_values=False).ravel()  # outside the building counts as nothing
    s1 = known.shape[2] + 2 * r
    s0 = (known.shape[1] + 2 * r) * s1
    centre = (cells[:, 0] + r) * s0 + (cells[:, 1] + r) * s1 + (cells[:, 2] + r)
    off = table.offsets.astype(np.int64)
    blk = table.pair_blocker.astype(np.int64)
    flat_off = off[:, 0] * s0 + off[:, 1] * s1 + off[:, 2]
    flat_blk = blk[:, 0] * s0 + blk[:, 1] * s1 + blk[:, 2]
    hit = blocked[centre[:, None] + flat_blk[None, :]]  # (M, Q): the pair's occluder is blocked
    rows = np.repeat(np.arange(m, dtype=np.int64) * n_off, hit.sum(axis=1))
    hidden = np.zeros(m * n_off, dtype=bool)
    hidden[rows + np.broadcast_to(table.pair_target, hit.shape)[hit]] = True
    seen_unknown = unknown[centre[:, None] + flat_off[None, :]] & ~hidden.reshape(m, n_off)
    return seen_unknown.sum(axis=1).astype(np.int64)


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

    `gainlos` (los=True): unknown cells c would see by sensor.ray_table, K_BLOCKED occluding and unknown cells taken
    as see-through, divided by P[c].
    """

    def __init__(self, sensor_radius: int | None = None, *, los: bool = False):
        super().__init__(sensor_radius)
        self.los = los
        if los:
            self.table = ray_table(self.radius)
        else:
            self.offsets = ball_offsets(self.radius)

    def score(self, known, cells, p):
        if self.los:
            return los_gain_scores(known, cells, self.table), p
        return gain_scores(known, cells, self.offsets), p


class OraclePolicy:
    """`oracle`: the map-aware greedy explorer, the only method that reads the true grid.

    begin(building) computes H on the true grid and, for every reachable free cell, the free cells visible from it
    (sensor.visible). At each step P, the candidates, the scores and the first move T all use the true grid:
    candidates are reachable free cells with P >= 1 and P + H <= battery whose newly revealed free cells (visible
    free cells that are K_UNKNOWN now) number more than 0; score = that number / P.
    """

    needs_truth = True

    def __init__(self, sensor_radius: int | None = None):
        self.radius = SENSOR_RADIUS if sensor_radius is None else int(sensor_radius)
        self.table = ray_table(self.radius)
        self.building: Building | None = None

    def begin(self, building: Building) -> None:
        grid = building.grid
        self.building = building
        self.home = bfs_distances3(grid, building.start)
        self.cells = np.argwhere(self.home >= 0).astype(np.int64)  # (z, y, x) order
        shape = grid.shape
        owner, seen = [], []
        for i, cell in enumerate(self.cells):
            vis = visible(grid, tuple(int(v) for v in cell), self.table)
            vis = vis[grid[vis[:, 0], vis[:, 1], vis[:, 2]] == FREE]
            seen.append(np.ravel_multi_index((vis[:, 0], vis[:, 1], vis[:, 2]), shape))
            owner.append(np.full(len(vis), i, dtype=np.int64))
        self.owner = np.concatenate(owner)
        self.seen = np.concatenate(seen)

    def __call__(self, obs, mask, state: ExploreState) -> int:
        if self.building is None:
            raise RuntimeError("oracle needs begin(building) before the episode")
        grid, home, cells = self.building.grid, self.home, self.cells
        unknown = (np.asarray(state.known) == K_UNKNOWN).ravel()
        gain = np.bincount(self.owner, weights=unknown[self.seen], minlength=len(cells)).astype(np.int64)
        p = bfs_distances3(grid, state.pos)[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
        h = home[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
        keep = (gain > 0) & (p >= 1) & (p + h <= int(state.battery))
        if not keep.any():
            return home_step(state, home)
        target = pick_best(cells[keep], gain[keep], p[keep])
        return first_step(grid, state.pos, target)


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
        return OraclePolicy(sensor_radius)
    raise ValueError(f"unknown rule-based method {method!r}")
