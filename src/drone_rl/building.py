"""Building generator "floor-v1": a floor plan raised to `height`, lintels over doors, furniture and beams.

Contract: docs/dev/02-contracts.md, section 6 (the order of the steps and of the random draws is part of it).
The floor plan comes from mapgen (its own generator, "rdiv-v1"); furniture uses a separate generator
np.random.default_rng([seed, 7]), so the plan never depends on height or furniture.
"""
from __future__ import annotations

import numpy as np

from . import contract as c
from .mapgen import bfs_distances, generate_with_doors

__all__ = ["GENERATOR", "generate", "stage_building"]

GENERATOR = "floor-v1"
FURNITURE_STREAM = 7  # furniture rng = default_rng([seed, FURNITURE_STREAM])
MIN_BAR = 3  # bars shorter than this are not placed
ATTEMPTS_PER_CELL = 50  # bar draws allowed per footprint cell of the target
MIN_REACHABLE = 50  # fewer reachable free cells than this: clear the furniture and draw again
MAX_REDRAWS = 20  # redraws after the first try before giving up
SHELF, DESK, BEAM = 0, 1, 2


def _reach(free: np.ndarray, start) -> np.ndarray:
    """Cells of the boolean `free` connected to `start` over 6 directions (frontier dilation)."""
    reach = np.zeros_like(free)
    if not free[start]:
        return reach
    reach[start] = True
    front = reach.copy()
    todo = free & ~reach
    while front.any():
        g = np.zeros_like(front)
        g[1:] |= front[:-1]
        g[:-1] |= front[1:]
        g[:, 1:] |= front[:, :-1]
        g[:, :-1] |= front[:, 1:]
        g[:, :, 1:] |= front[:, :, :-1]
        g[:, :, :-1] |= front[:, :, 1:]
        g &= todo
        reach |= g
        todo &= ~g
        front = g
    return reach


def _levels(kind: int, height: int) -> slice:
    """Levels a bar of `kind` blocks (section 6, step 4)."""
    if kind == SHELF:
        return slice(0, height - c.BEAM_DEPTH)
    if kind == DESK:
        return slice(1, 2)
    return slice(height - c.BEAM_DEPTH, height)


def _grow(cand: np.ndarray, used: np.ndarray, y: int, x: int, horizontal: bool, max_len: int) -> list:
    """Bar cells from (y, x): negative side first, then alternate; a side stops at a non-candidate or used cell."""
    dy, dx = (0, 1) if horizontal else (1, 0)
    n = cand.shape[0]
    cells = [(y, x)]
    ends = {-1: (y, x), 1: (y, x)}
    open_ = {-1: True, 1: True}
    side = -1
    while len(cells) < max_len and (open_[-1] or open_[1]):
        if not open_[side]:
            side = -side
        ey, ex = ends[side]
        ny, nx = ey + side * dy, ex + side * dx
        if 0 <= ny < n and 0 <= nx < n and cand[ny, nx] and not used[ny, nx]:
            cells.append((ny, nx))
            ends[side] = (ny, nx)
        else:
            open_[side] = False
        side = -side
    return cells


def _furnish(grid: np.ndarray, cand: np.ndarray, cand_list: np.ndarray, start, target: int, mix,
             rng: np.random.Generator) -> None:
    """Place bars into `grid` (in place) until their footprint reaches `target` or the draws run out."""
    height, size = grid.shape[0], grid.shape[1]
    used = np.zeros((size, size), dtype=bool)
    free = grid == c.FREE
    reach = _reach(free, start)
    n_reach = int(reach.sum())
    footprint = 0
    if target <= 0 or len(cand_list) == 0:
        return
    for _ in range(ATTEMPTS_PER_CELL * target):
        if footprint >= target:
            break
        y, x = (int(v) for v in cand_list[rng.integers(len(cand_list))])
        horizontal = int(rng.integers(2)) == 0  # 0: along x, 1: along y
        kind = int(rng.choice(3, p=mix))
        if used[y, x]:
            continue  # bars never overlap
        cells = _grow(cand, used, y, x, horizontal, size // 2)
        if len(cells) < MIN_BAR:
            continue
        ys = np.array([p[0] for p in cells])
        xs = np.array([p[1] for p in cells])
        lv = _levels(kind, height)
        trial = free.copy()
        trial[lv, ys, xs] = False
        if not trial[:, ys, xs].any(axis=0).all():
            continue  # would seal a whole column
        newly = int((free[:, ys, xs] & ~trial[:, ys, xs]).sum())
        new_reach = _reach(trial, start)
        if int(new_reach.sum()) < n_reach - newly:
            continue  # would split the reachable space
        free, reach, n_reach = trial, new_reach, int(new_reach.sum())
        grid[lv, ys, xs] = c.WALL
        used[ys, xs] = True
        footprint += len(cells)


def generate(size: int, seed: int, *, height: int, furniture_density: float = 0.12, mix=(0.4, 0.3, 0.3),
             lintel_depth: int = c.LINTEL_DEPTH, **plan_args) -> c.Building:
    """One building. Same (size, seed, height, arguments) -> same building."""
    if not 0 <= lintel_depth < height:
        raise ValueError(f"need 0 <= lintel_depth < height, got lintel_depth={lintel_depth}, height={height}")
    mix = tuple(float(m) for m in mix)
    plan, doors = generate_with_doors(size, seed, **plan_args)
    plan_free = plan.grid == c.FREE
    # step 2-3: walls on every level, lintels over doors
    base = np.repeat(plan.grid[None, :, :], height, axis=0).astype(np.uint8)
    base[height - lintel_depth:, doors] = c.WALL
    # step 5 (fixed before step 4): the start
    sy, sx = plan.start
    start = (0, int(sy), int(sx))
    # step 4: candidates, computed once before any furniture, (y, x) lexicographic
    beside = np.zeros_like(doors)
    beside[1:] |= doors[:-1]
    beside[:-1] |= doors[1:]
    beside[:, 1:] |= doors[:, :-1]
    beside[:, :-1] |= doors[:, 1:]
    cand = plan_free & (bfs_distances(plan.grid, (int(sy), int(sx))) >= 0) & ~doors & ~beside
    cand[sy, sx] = False
    cand_list = np.argwhere(cand)
    floor0 = int(_reach(base == c.FREE, start).any(axis=0).sum())
    target = round(furniture_density * floor0)

    plan_params = {k: v for k, v in plan.params.items() if k not in ("generator", "size")}
    params = {"size": size, "height": height, "furniture_density": furniture_density, "mix": mix,
              "lintel_depth": lintel_depth, "beam_depth": c.BEAM_DEPTH, **plan_params,
              "generator": GENERATOR, "plan_generator": plan.params["generator"]}
    rng = np.random.default_rng([seed, FURNITURE_STREAM])
    for _ in range(1 + MAX_REDRAWS):
        grid = base.copy()
        _furnish(grid, cand, cand_list, start, target, mix, rng)
        building = c.finish_building(grid, start, seed, params)
        if building.n_reachable >= MIN_REACHABLE:
            return building
    raise RuntimeError(f"fewer than {MIN_REACHABLE} reachable cells after {MAX_REDRAWS} redraws "
                       f"(size={size}, seed={seed}, height={height})")


def stage_building(k: int, seed: int) -> c.Building:
    """The building of curriculum stage k for `seed` (contract.STAGES). Stages 3 and 4 share their buildings."""
    s = c.stage(k)
    return generate(s["size"], seed, height=s["height"], **s["gen"])
