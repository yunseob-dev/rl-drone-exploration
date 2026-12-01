"""Floor-plan generator: rooms + doors by recursive division, optional pillars. Owner: rlpipe-dev1."""
from __future__ import annotations

from collections import deque

import numpy as np

from .core import DIRS, FREE, WALL, Cell, Instance, max_steps

GENERATOR = "rdiv-v1"


def bfs_distances(grid: np.ndarray, src: Cell) -> np.ndarray:
    """Moves from src to every cell; -1 for walls and unreachable cells."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    if grid[src] != FREE:
        return dist
    free = (np.asarray(grid) == FREE).tolist()
    d = [[-1] * w for _ in range(h)]
    d[src[0]][src[1]] = 0
    queue = deque([src])
    while queue:
        y, x = queue.popleft()
        for sy, sx in DIRS:
            ny, nx = y + sy, x + sx
            if 0 <= ny < h and 0 <= nx < w and free[ny][nx] and d[ny][nx] < 0:
                d[ny][nx] = d[y][x] + 1
                queue.append((ny, nx))
    dist[:] = d
    return dist


def _free_at(grid: np.ndarray, y: int, x: int) -> bool:
    return 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1] and grid[y, x] == FREE


def _cut_doors(line: np.ndarray, rng: np.random.Generator, doors: int, width: int, record: list | None = None) -> None:
    """Open one door of `width` inside each of `doors` equal segments of a wall line (a view).

    record (drone-dev1): when a list is given, the opened indices along `line` are appended to it.
    """
    n = len(line)
    edges = [i * n // doors for i in range(doors + 1)]
    for a, b in zip(edges, edges[1:]):
        if b > a:
            w = min(width, b - a)
            p = int(rng.integers(a, b - w + 1))
            line[p : p + w] = FREE
            if record is not None:
                record.extend(range(p, p + w))


def _divide(grid, rng, y0, x0, y1, x1, min_room, doors, width, record: list | None = None) -> int:
    """Split [y0..y1] x [x0..x1] recursively; returns the number of rooms made.

    record (drone-dev1): when a list is given, every cell opened by _cut_doors is appended as (y, x).
    """
    span = 2 * min_room + 1
    h, w = y1 - y0 + 1, x1 - x0 + 1
    can_v, can_h = w >= span, h >= span
    if not (can_v or can_h):
        return 1
    if can_v and can_h:
        vertical = w > h if w != h else bool(rng.integers(2))
    else:
        vertical = can_v
    if vertical:  # wall at column x; skip columns that would block a parent door above/below
        cands = [x for x in range(x0 + min_room, x1 - min_room + 1)
                 if not (_free_at(grid, y0 - 1, x) or _free_at(grid, y1 + 1, x))]
    else:
        cands = [y for y in range(y0 + min_room, y1 - min_room + 1)
                 if not (_free_at(grid, y, x0 - 1) or _free_at(grid, y, x1 + 1))]
    if not cands:
        return 1
    c = cands[int(rng.integers(len(cands)))]
    opened: list | None = None if record is None else []
    if vertical:
        grid[y0 : y1 + 1, c] = WALL
        _cut_doors(grid[y0 : y1 + 1, c], rng, doors, width, opened)
        if record is not None:
            record.extend((y0 + i, c) for i in opened)
        return (_divide(grid, rng, y0, x0, y1, c - 1, min_room, doors, width, record)
                + _divide(grid, rng, y0, c + 1, y1, x1, min_room, doors, width, record))
    grid[c, x0 : x1 + 1] = WALL
    _cut_doors(grid[c, x0 : x1 + 1], rng, doors, width, opened)
    if record is not None:
        record.extend((c, x0 + i) for i in opened)
    return (_divide(grid, rng, y0, x0, c - 1, x1, min_room, doors, width, record)
            + _divide(grid, rng, c + 1, x0, y1, x1, min_room, doors, width, record))


def _place_pillars(grid: np.ndarray, rng: np.random.Generator, density: float) -> None:
    """1x1 / 2x2 pillars with a free 8-neighbour margin, so no door or passage is ever sealed."""
    target = round(density * int((grid == FREE).sum()))
    size = grid.shape[0]
    covered = 0
    for _ in range(100 * target):
        if covered >= target:
            break
        y, x = (int(v) for v in rng.integers(size, size=2))
        k = 1 + int(rng.integers(2))
        if y + k > size or x + k > size:
            continue
        if (grid[max(y - 1, 0) : y + k + 1, max(x - 1, 0) : x + k + 1] == WALL).any():
            continue
        grid[y : y + k, x : x + k] = WALL
        covered += k * k


def _largest_component(grid: np.ndarray) -> np.ndarray:
    label = np.full(grid.shape, -1, dtype=np.int32)
    best, best_n = None, 0
    for y, x in np.argwhere(grid == FREE):
        if label[y, x] >= 0:
            continue
        comp = bfs_distances(grid, (int(y), int(x))) >= 0
        label[comp] = 0
        if comp.sum() > best_n:
            best, best_n = comp, int(comp.sum())
    return np.argwhere(best)


def generate(
    size: int,
    seed: int,
    *,
    doors_per_wall: int = 2,
    min_room: int = 4,
    obstacle_density: float = 0.0,
    min_start_goal_dist: int | None = None,
    door_width: int = 2,
) -> Instance:
    if doors_per_wall < 1:
        raise ValueError(f"doors_per_wall must be >= 1, got {doors_per_wall}")
    if door_width < 1 or min_room < 1:
        raise ValueError(f"door_width and min_room must be >= 1, got {door_width}, {min_room}")
    if min_start_goal_dist is None:
        min_start_goal_dist = size // 2
    rng = np.random.default_rng(seed)
    grid = np.full((size, size), FREE, dtype=np.uint8)
    _divide(grid, rng, 0, 0, size - 1, size - 1, min_room, doors_per_wall, door_width)
    if obstacle_density > 0:
        _place_pillars(grid, rng, obstacle_density)

    cells = _largest_component(grid)
    for _ in range(100):
        sy, sx = (int(v) for v in cells[int(rng.integers(len(cells)))])
        dist = bfs_distances(grid, (sy, sx))
        man = np.abs(cells[:, 0] - sy) + np.abs(cells[:, 1] - sx)
        d = dist[cells[:, 0], cells[:, 1]]
        cands = cells[(man >= min_start_goal_dist) & (man > 0) & (d <= max_steps(size))]
        if len(cands):
            gy, gx = (int(v) for v in cands[int(rng.integers(len(cands)))])
            break
    else:
        raise RuntimeError(f"no start/goal pair with manhattan >= {min_start_goal_dist} (size={size}, seed={seed})")

    params = {
        "size": size,
        "doors_per_wall": doors_per_wall,
        "min_room": min_room,
        "door_width": door_width,
        "obstacle_density": obstacle_density,
        "min_start_goal_dist": min_start_goal_dist,
        "generator": GENERATOR,
    }
    return Instance(grid, (sy, sx), (gy, gx), seed, params)


def generate_with_doors(size: int, seed: int, **plan_args) -> tuple[Instance, np.ndarray]:
    """(plan, door cells): the plan is exactly generate(size, seed, **plan_args); doors is an (H, W) bool array.

    Added by drone-dev1 (docs/dev/02-contracts.md, section 6). A door cell is a cell opened by _cut_doors that is
    still free after _place_pillars. The division and pillars are replayed with the same generator and draw
    order as generate, with only the record argument added; the replayed grid is checked against the plan.
    """
    inst = generate(size, seed, **plan_args)
    p = inst.params
    rng = np.random.default_rng(seed)
    grid = np.full((size, size), FREE, dtype=np.uint8)
    opened: list = []
    _divide(grid, rng, 0, 0, size - 1, size - 1, p["min_room"], p["doors_per_wall"], p["door_width"], opened)
    if p["obstacle_density"] > 0:
        _place_pillars(grid, rng, p["obstacle_density"])
    if not np.array_equal(grid, inst.grid):
        raise RuntimeError("replayed plan differs from generate()")  # cannot happen unless generate changes
    doors = np.zeros((size, size), dtype=bool)
    for y, x in opened:
        doors[y, x] = True
    doors &= inst.grid == FREE
    return inst, doors


# Curriculum. A stage's plan is generate(s["size"], seed, **s["gen"]).
STAGES: list[dict] = [
    {"stage": 1, "name": "empty", "size": 16,
     "gen": {"doors_per_wall": 2, "min_room": 16, "obstacle_density": 0.03}},
    {"stage": 2, "name": "rooms_easy", "size": 16,
     "gen": {"doors_per_wall": 3, "min_room": 7, "obstacle_density": 0.02}},  # 2-4 rooms, mean 3.4
    {"stage": 3, "name": "rooms", "size": 32,
     "gen": {"doors_per_wall": 2, "min_room": 9, "obstacle_density": 0.02}},  # 4-9 rooms, mean 6.5
    {"stage": 4, "name": "rooms_hard", "size": 48,
     "gen": {"doors_per_wall": 1, "min_room": 10, "obstacle_density": 0.02}},  # 9-16 rooms, mean 11.7
]


def stage(k: int) -> dict:
    return next(s for s in STAGES if s["stage"] == k)
