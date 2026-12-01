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

from dataclasses import dataclass
from functools import cmp_to_key

import numpy as np

from .contract import (
    A_LAND, A_RETURN, BATTERY_NORM, CAND_FEATS, CAND_K, FREE, GAIN_NORM, HEIGHT_MAX, HL_N_ACTIONS, K_BLOCKED, K_FREE,
    K_UNKNOWN, N_MOVES, SEL_A_RETURN, SEL_FEATS, SEL_K, SEL_N_ACTIONS, SEL_REDECIDE, SENSOR_RADIUS, SIZE_MAX,
    Building, Cell3, ExploreState, in_bounds, neighbor, passable,
)
from .sensor import RayTable, ray_table, visible

__all__ = [
    "Candidates", "GainFrontier", "HLFirst", "NearestFrontier", "OracleCandPolicy", "OraclePolicy", "RandomPolicy", "ball_offsets", "candidates",
    "distances", "first_step", "frontier_cells", "frontier_ph", "gain_scores", "hl_features", "hl_mask", "home_step",
    "los_gain_scores", "make_frontier_policy", "pick_best", "revealed_last_step", "sel_features", "sel_mask",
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


def _ball_rows(radius: int) -> np.ndarray:
    """(K, 3) rows (dz, dy, hx) of the sensor ball: for each (dz, dy) the ball holds dx in [-hx, hx]."""
    off = ball_offsets(radius)
    rows = {}
    for dz, dy, dx in off:
        rows[(int(dz), int(dy))] = max(rows.get((int(dz), int(dy)), 0), int(dx))
    return np.array([(dz, dy, hx) for (dz, dy), hx in sorted(rows.items())], dtype=np.int64).reshape(-1, 3)


def gain_scores(known: np.ndarray, cells: np.ndarray, radius: int) -> np.ndarray:
    """For each cell, the number of K_UNKNOWN cells inside the building within the sensor ball of `radius` around it
    (dz^2 + dy^2 + dx^2 <= radius^2, occlusion ignored). Summed row by row with prefix sums along x."""
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
    if len(cells) == 0:
        return np.zeros(0, dtype=np.int64)
    r = int(radius)
    unknown = np.pad(np.asarray(known) == K_UNKNOWN, r, constant_values=False)  # outside counts as nothing
    pre = np.zeros(unknown.shape[:2] + (unknown.shape[2] + 1,), dtype=np.int32)
    np.cumsum(unknown, axis=2, out=pre[:, :, 1:])  # pre[..., j] = unknown cells in [0, j)
    rows = _ball_rows(r)
    z = cells[:, None, 0] + rows[None, :, 0] + r
    y = cells[:, None, 1] + rows[None, :, 1] + r
    x = cells[:, None, 2] + r
    hx = rows[None, :, 2]
    return (pre[z, y, x + hx + 1] - pre[z, y, x - hx]).sum(axis=1).astype(np.int64)


def distances(grid: np.ndarray, src: Cell3, stop: Cell3 | None = None) -> np.ndarray:
    """Moves from src over the FREE cells of `grid` (6 directions), -1 elsewhere: the same values as
    mapgen3d.bfs_distances3 (02-contracts.md, section 4), computed one numpy wavefront at a time.

    With `stop`, the search ends once `stop` is reached; cells farther than stop stay -1.
    """
    grid = np.asarray(grid)
    d, h, w = grid.shape
    free = np.zeros((d + 2, h + 2, w + 2), dtype=bool)
    free[1:-1, 1:-1, 1:-1] = grid == FREE
    s1 = w + 2
    s0 = (h + 2) * s1
    open_ = free.ravel()  # a fresh array: cells are closed as they are reached
    dist = np.full(open_.shape, -1, dtype=np.int32)

    def flat(cell) -> int:
        return (int(cell[0]) + 1) * s0 + (int(cell[1]) + 1) * s1 + int(cell[2]) + 1

    start = flat(src)
    if open_[start]:
        steps = np.array([s0, -s0, s1, -s1, 1, -1], dtype=np.int64)
        goal = None if stop is None else flat(stop)
        dist[start] = 0
        open_[start] = False
        front = np.array([start], dtype=np.int64)
        k = 0
        while front.size and (goal is None or dist[goal] < 0):
            k += 1
            nb = (front[:, None] + steps).ravel()
            nb = np.unique(nb[open_[nb]])
            open_[nb] = False
            dist[nb] = k
            front = nb
    return dist.reshape(free.shape)[1:-1, 1:-1, 1:-1].copy()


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

    T = distances(grid, target) (= bfs_distances3); the lowest direction d with T[neighbor(pos, d)] == T[pos] - 1.
    The search stops once pos is reached: T[pos] and T one less are already final then.
    """
    t = distances(grid, target, stop=pos)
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


def frontier_ph(state: ExploreState) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(passable grid, frontier cells, P, H) over the drone's map; P and H are -1 where unreachable."""
    grid = passable(state.known)
    cells = frontier_cells(state.known)
    if len(cells) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return grid, cells, empty, empty
    p = distances(grid, state.pos)[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
    h = np.asarray(state.dist_home)[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
    return grid, cells, p, h


class _Frontier:
    """Shared step for the frontier methods: P over the drone's map, filter, score, first move."""

    needs_truth = False

    def __init__(self, sensor_radius: int | None = None):
        self.radius = SENSOR_RADIUS if sensor_radius is None else int(sensor_radius)

    def score(self, known: np.ndarray, cells: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def __call__(self, obs, mask, state: ExploreState) -> int:
        grid, cells, p, h = frontier_ph(state)
        keep = (p >= 1) & (h >= 0) & (p + h <= int(state.battery))
        cells, p = cells[keep], p[keep]
        if len(cells) == 0:
            return home_step(state, state.dist_home)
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
            self.rows = _ball_rows(self.radius)

    def score(self, known, cells, p):
        if self.los:
            return los_gain_scores(known, cells, self.table), p
        return gain_scores(known, cells, self.radius), p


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
        self.home = distances(grid, building.start)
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
        p = distances(grid, state.pos)[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
        h = home[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
        keep = (gain > 0) & (p >= 1) & (p + h <= int(state.battery))
        if not keep.any():
            return home_step(state, home)
        target = pick_best(cells[keep], gain[keep], p[keep])
        return first_step(grid, state.pos, target)


class OracleCandPolicy(OraclePolicy):
    """`oracle_cand<K>` (EXP-04, check 1): the oracle's choice restricted to the high-level action space.

    It moves by the high-level macro rule (macro.MacroController, 02-contracts.md section 12b). At every decision
    it scores candidates(state, k=K, shield=True) with the true grid: free cells it would newly reveal (the oracle's
    count) / P, P being the candidate's distance over the drone's map. The best one wins (ties: smaller P, then the
    smaller cell); only candidates that would reveal something count, and with none left it returns home. Since
    shielded candidates keep P + H <= battery, it always comes back. Greedy, so not a true upper bound.
    """

    def __init__(self, k: int, sensor_radius: int | None = None):
        super().__init__(sensor_radius)
        self.k = int(k)
        self.macro = None

    def begin(self, building: Building) -> None:
        super().begin(building)
        self.row = np.full(building.grid.size, -1, dtype=np.int64)  # flat cell -> row of self.cells
        self.row[np.ravel_multi_index(tuple(self.cells.T), building.grid.shape)] = np.arange(len(self.cells))
        self.bounds = np.searchsorted(self.owner, np.arange(len(self.cells) + 1))  # owner is sorted by row
        from .macro import MacroController  # macro imports this module: import it here, not at the top

        self.macro = MacroController()

    def gains(self, known: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Free cells each (true-map reachable) cell would newly reveal, by the oracle's visibility table."""
        unknown = (np.asarray(known) == K_UNKNOWN).ravel()
        rows = self.row[np.ravel_multi_index(tuple(np.asarray(cells, dtype=np.int64).T), known.shape)]
        return np.array([int(unknown[self.seen[self.bounds[r]:self.bounds[r + 1]]].sum()) for r in rows],
                        dtype=np.int64)

    def __call__(self, obs, mask, state: ExploreState) -> int:
        if self.building is None:
            raise RuntimeError("oracle_cand needs begin(building) before the episode")
        if state.steps == 0 and int(state.battery) == int(state.battery0):
            self.macro.reset()  # a new episode: no macro carried over
        if self.macro.needs_decision(state):
            cand = candidates(state, k=self.k, table=self.table, shield=True)
            chosen = None
            if len(cand.cells):
                gain = self.gains(state.known, cand.cells)
                ok = gain > 0
                if ok.any():
                    best = pick_best(cand.cells[ok], gain[ok], cand.p[ok])
                    chosen = next(i for i, cell in enumerate(cand.cells) if tuple(int(v) for v in cell) == best)
            if chosen is None:
                self.macro.start(A_RETURN, cand)
            else:
                # Hand the controller the chosen candidate as slot 0: its action numbers stop at A_RETURN = CAND_K,
                # so with K > CAND_K a slot index >= CAND_K would read as "return home".
                one = Candidates(*(arr[chosen:chosen + 1] for arr in (cand.cells, cand.p, cand.h, cand.los_gain,
                                                                       cand.ball_gain)))
                self.macro.start(0, one)
        return self.macro.next_action(state)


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


# --- High-level action (02-contracts.md, section 12b, decision 24): ranked frontier candidates for the policy

@dataclass(frozen=True)
class Candidates:
    cells: np.ndarray  # (n, 3) int, n <= CAND_K, in rank order
    p: np.ndarray  # (n,) int, moves from the drone (passable(known))
    h: np.ndarray  # (n,) int, moves to the start (state.dist_home)
    los_gain: np.ndarray  # (n,) int, numerator of gainlos (los_gain_scores)
    ball_gain: np.ndarray  # (n,) int, numerator of gain (gain_scores)


def _rank_cmp(a: tuple, b: tuple) -> int:
    """pick_best's order: larger los_gain / P first (integer cross products), then smaller P, then smaller cell."""
    (ga, pa, ca), (gb, pb, cb) = a, b
    lhs, rhs = ga * pb, gb * pa
    if lhs != rhs:
        return -1 if lhs > rhs else 1
    if pa != pb:
        return -1 if pa < pb else 1
    return -1 if ca < cb else (1 if ca > cb else 0)


def candidates(state: ExploreState, *, k: int = CAND_K, table: RayTable | None = None, radius: int | None = None,
               shield: bool = False) -> Candidates:
    """The k best frontier cells for the high-level policy: P >= 1, H >= 0, P <= battery (and P + H <= battery
    with shield), ranked like gainlos. When every candidate also satisfies P + H <= battery, the first one is the
    cell gainlos would pick."""
    if table is None:
        table = ray_table(SENSOR_RADIUS if radius is None else int(radius))
    _, cells, p, h = frontier_ph(state)
    b = int(state.battery)
    keep = (p >= 1) & (h >= 0) & (p <= b)
    if shield:
        keep &= p + h <= b
    cells, p, h = cells[keep], p[keep], h[keep]
    los = los_gain_scores(state.known, cells, table)
    order = sorted(range(len(cells)), key=cmp_to_key(lambda i, j: _rank_cmp(
        (int(los[i]), int(p[i]), tuple(int(v) for v in cells[i])),
        (int(los[j]), int(p[j]), tuple(int(v) for v in cells[j])))))[:k]
    idx = np.array(order, dtype=np.int64)
    cells, p, h, los = cells[idx].reshape(-1, 3), p[idx], h[idx], los[idx]
    ball = gain_scores(state.known, cells, table.radius)
    return Candidates(cells.astype(np.int64), p.astype(np.int64), h.astype(np.int64), los.astype(np.int64),
                      ball.astype(np.int64))


def _slot_rows(cand: Candidates, state: ExploreState, k: int) -> np.ndarray:
    """(k, CAND_FEATS) float32: the 12b features of each slot, empty slots all 0."""
    out = np.zeros((k, CAND_FEATS), dtype=np.float32)
    n = min(len(cand.cells), k)
    if n:
        p, h = cand.p[:n].astype(np.float64), cand.h[:n].astype(np.float64)
        d = cand.cells[:n] - np.asarray(state.pos, dtype=np.int64)
        out[:n, 0] = 1.0
        out[:n, 1] = p / BATTERY_NORM
        out[:n, 2] = h / BATTERY_NORM
        out[:n, 3] = (int(state.battery) - p - h) / BATTERY_NORM
        out[:n, 4] = cand.los_gain[:n] / GAIN_NORM
        out[:n, 5] = cand.ball_gain[:n] / GAIN_NORM
        out[:n, 6] = cand.los_gain[:n] / p / GAIN_NORM
        out[:n, 7] = d[:, 0] / HEIGHT_MAX
        out[:n, 8] = d[:, 1] / SIZE_MAX
        out[:n, 9] = d[:, 2] / SIZE_MAX
    return out


def hl_features(cand: Candidates, state: ExploreState) -> np.ndarray:
    """(CAND_K * CAND_FEATS,) float32, one row per slot (empty slots all 0):
    [1, P, H, battery - P - H (all / BATTERY_NORM), los_gain, ball_gain, los_gain / P (all / GAIN_NORM),
     dz / HEIGHT_MAX, dy / SIZE_MAX, dx / SIZE_MAX] with d = candidate - drone."""
    return _slot_rows(cand, state, CAND_K).ravel()


def hl_mask(cand: Candidates) -> np.ndarray:
    """(HL_N_ACTIONS,) bool: candidate slots that hold a cell, and A_RETURN always."""
    mask = np.zeros(HL_N_ACTIONS, dtype=bool)
    mask[:min(len(cand.cells), CAND_K)] = True
    mask[A_RETURN] = True
    return mask


# --- Selection-only policy (02-contracts.md, section 12c, decision 25, EXP-05)

def sel_features(cand: Candidates, state: ExploreState) -> np.ndarray:
    """(SEL_K * SEL_FEATS,) float32: per slot the 12b ten, then P / battery, (P + H) / battery and
    (los_gain / P) / max over this decision's slots (slot 0 is 1.0 since candidates are ranked by it).
    Empty slots are all 0."""
    out = np.zeros((SEL_K, SEL_FEATS), dtype=np.float32)
    out[:, :CAND_FEATS] = _slot_rows(cand, state, SEL_K)
    n = min(len(cand.cells), SEL_K)
    if n:
        b = int(state.battery)
        p, h = cand.p[:n].astype(np.float64), cand.h[:n].astype(np.float64)
        ratio = cand.los_gain[:n] / p
        top = ratio.max()
        out[:n, CAND_FEATS] = p / b  # candidates are shielded, so b >= P + H >= 1 whenever one exists
        out[:n, CAND_FEATS + 1] = (p + h) / b
        out[:n, CAND_FEATS + 2] = ratio / top if top > 0 else 0.0
    return out.ravel()


def sel_mask(cand: Candidates) -> np.ndarray:
    """(SEL_N_ACTIONS,) bool: the candidate slots when there is any (return closed), else SEL_A_RETURN alone.
    So a selection policy always comes back: it can only go where it can return from, and returns otherwise."""
    mask = np.zeros(SEL_N_ACTIONS, dtype=bool)
    n = min(len(cand.cells), SEL_K)
    if n:
        mask[:n] = True
    else:
        mask[SEL_A_RETURN] = True
    return mask


def revealed_last_step(state: ExploreState) -> bool:
    """Re-decision rule B's trigger: the move that led here revealed at least one cell."""
    return state.steps > 0 and bool((np.asarray(state.reveal_step) == state.steps).any())


class HLFirst:
    """`hl_first_a` / `hl_first_b` (EXP-05 stage 0): always selection slot 0 (the gainlos cell among the shielded
    candidates(k=SEL_K)), home when there is none, moved by the high-level macro rule.

    redecide "A": decide when the target is reached or no longer a frontier cell (12b). "B": also after every move
    that revealed a cell. A return is never reconsidered. No state is kept across episodes (reset at steps == 0).
    """

    needs_truth = False

    def __init__(self, redecide: str, sensor_radius: int | None = None):
        if redecide not in SEL_REDECIDE:
            raise ValueError(f"redecide must be one of {SEL_REDECIDE}, got {redecide!r}")
        self.redecide = redecide
        self.table = ray_table(SENSOR_RADIUS if sensor_radius is None else int(sensor_radius))
        from .macro import MacroController  # macro imports this module: import it here, not at the top

        self.macro = MacroController()
        self.decisions = 0  # decisions in the current episode (EXP-05 reports decisions per episode)

    def needs_decision(self, state: ExploreState) -> bool:
        if self.macro.needs_decision(state):
            return True
        return self.redecide == "B" and self.macro.mode == "cand" and revealed_last_step(state)

    def __call__(self, obs, mask, state: ExploreState) -> int:
        if state.steps == 0:
            self.macro.reset()
            self.decisions = 0
        if self.needs_decision(state):
            cand = candidates(state, k=SEL_K, table=self.table, shield=True)
            self.decisions += 1
            if len(cand.cells):
                # slot 0 only, handed over as the controller's slot 0 (its return number would collide otherwise)
                one = Candidates(*(arr[:1] for arr in (cand.cells, cand.p, cand.h, cand.los_gain, cand.ball_gain)))
                self.macro.start(0, one)
            else:
                self.macro.start(A_RETURN, cand)
        return self.macro.next_action(state)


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
    if method in ("hl_first_a", "hl_first_b"):
        return HLFirst(method[-1].upper(), sensor_radius)
    if method.startswith("oracle_cand") and method[len("oracle_cand"):].isdigit():
        return OracleCandPolicy(int(method[len("oracle_cand"):]), sensor_radius)
    raise ValueError(f"unknown rule-based method {method!r}")
