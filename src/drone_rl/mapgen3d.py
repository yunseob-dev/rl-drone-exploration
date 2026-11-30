"""Ceiling-plenum generator: the 2D floor plan raised to full height, plus beams and ducts. Owner: rlpipe-dev1.

Contract (docs/dev/00-rules.md, 생성기 mapgen3d):
- the floor plan is mapgen.generate(size, seed, **plan args) unchanged; its walls fill every level
- depth 1 stops there, so the result equals core3d.lift of the 2D plan
- depth >= 2 adds bars: straight horizontal obstacles one cell wide that fill only part of the height.
  A beam hangs from the ceiling (top levels), a duct sits on the bottom levels; a pipe passes over or under
- start / goal keep the floor plan's (y, x); only z is drawn
- bars and z use their own random stream, so the floor plan never depends on depth
"""
from __future__ import annotations

from collections import deque

import numpy as np

from . import mapgen
from .core3d import DIRS3, FREE, WALL, Cell3, Instance3, lift, max_steps

GENERATOR = "plenum-v1"
PLAN_KEYS = ("doors_per_wall", "min_room", "obstacle_density", "min_start_goal_dist", "door_width")


def bfs_distances3(grid: np.ndarray, src: Cell3) -> np.ndarray:
    """Moves from src to every cell over 6 directions; -1 for walls and unreachable cells."""
    d_, h, w = grid.shape
    dist = np.full(grid.shape, -1, dtype=np.int32)
    if grid[src] != FREE:
        return dist
    free = (np.asarray(grid) == FREE).tolist()
    d = [[[-1] * w for _ in range(h)] for _ in range(d_)]
    d[src[0]][src[1]][src[2]] = 0
    queue = deque([src])
    while queue:
        z, y, x = queue.popleft()
        for sz, sy, sx in DIRS3:
            nz, ny, nx = z + sz, y + sy, x + sx
            if 0 <= nz < d_ and 0 <= ny < h and 0 <= nx < w and free[nz][ny][nx] and d[nz][ny][nx] < 0:
                d[nz][ny][nx] = d[z][y][x] + 1
                queue.append((nz, ny, nx))
    dist[:] = d
    return dist


def _flood(free: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Cells of `free` connected to `seed` over 6 directions (vectorised dilation)."""
    reach = seed & free
    while True:
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown[:, :, 1:] |= reach[:, :, :-1]
        grown[:, :, :-1] |= reach[:, :, 1:]
        grown &= free
        if np.array_equal(grown, reach):
            return reach
        reach = grown


def _bar_cells(plan: np.ndarray, y: int, x: int, horizontal: bool, max_len: int) -> list[tuple[int, int]]:
    """Free (y, x) cells of a straight bar through (y, x), grown both ways until a floor-plan wall or max_len."""
    dy, dx = (0, 1) if horizontal else (1, 0)
    cells = [(y, x)]
    for sign in (1, -1):
        cy, cx = y, x
        while len(cells) < max_len:
            cy, cx = cy + sign * dy, cx + sign * dx
            if not (0 <= cy < plan.shape[0] and 0 <= cx < plan.shape[1]) or plan[cy, cx] != FREE:
                break
            cells.append((cy, cx))
    return cells


def _place_bars(grid: np.ndarray, plan: np.ndarray, main: np.ndarray, rng: np.random.Generator, *,
                density: float, height: int, max_len: int) -> list[dict]:
    """Add bars until they cover `density` of the floor plan's free cells; returns their descriptions.

    A bar is skipped when it would close a whole column or split the free space of `main`
    (the floor plan's largest component raised to full height), so no door or room is ever sealed.
    """
    depth = grid.shape[0]
    target = round(density * int((plan == FREE).sum()))
    covered: set[tuple[int, int]] = set()
    bars: list[dict] = []
    free_cells = np.argwhere(main[0])
    for _ in range(50 * max(target, 1)):
        if len(covered) >= target:
            break
        y, x = (int(v) for v in free_cells[int(rng.integers(len(free_cells)))])
        horizontal = bool(rng.integers(2))
        kind = "beam" if rng.integers(2) else "duct"
        levels = range(depth - height, depth) if kind == "beam" else range(0, height)
        cells = _bar_cells(plan, y, x, horizontal, max_len)
        if len(cells) < 3:
            continue
        trial = grid.copy()
        for cy, cx in cells:
            for z in levels:
                trial[z, cy, cx] = WALL
        if any((trial[:, cy, cx] == WALL).all() for cy, cx in cells):
            continue  # never close a whole column
        free = (trial == FREE) & main
        seed = np.zeros_like(free)
        sz, sy, sx = (int(v) for v in np.argwhere(free)[0])
        seed[sz, sy, sx] = True
        if not np.array_equal(_flood(free, seed), free):
            continue  # would split the space
        grid[:] = trial
        covered.update(cells)
        bars.append({"kind": kind, "cells": len(cells), "axis": "x" if horizontal else "y", "y": y, "x": x})
    return bars


def _free_levels(grid: np.ndarray, y: int, x: int) -> np.ndarray:
    return np.flatnonzero(grid[:, y, x] == FREE)


def generate(
    size: int,
    seed: int,
    *,
    depth: int,
    beam_density: float = 0.12,
    beam_height: int | None = None,
    beam_max_len: int | None = None,
    **plan_args,
) -> Instance3:
    """Space (depth, size, size). plan_args go to mapgen.generate unchanged (same names and defaults).

    beam_density: share of the floor plan's free cells under a bar footprint. beam_height: levels a bar
    fills (default depth // 2). beam_max_len: longest bar in cells (default size // 2).
    """
    unknown = set(plan_args) - set(PLAN_KEYS)
    if unknown:
        raise TypeError(f"unknown generator arguments {sorted(unknown)}")
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    base = mapgen.generate(size, seed, **plan_args)
    flat = lift(base)
    height = max(1, depth // 2) if beam_height is None else beam_height
    max_len = size // 2 if beam_max_len is None else beam_max_len
    params = {
        **base.params,
        "plan_generator": base.params["generator"],
        "generator": GENERATOR,
        "depth": depth,
        "beam_density": beam_density,
        "beam_height": height,
        "beam_max_len": max_len,
    }
    if depth == 1:
        return Instance3(flat.grid, flat.start, flat.goal, seed, {**params, "bars": 0})
    if not 1 <= height < depth:
        raise ValueError(f"beam_height must be in [1, depth), got {height} for depth {depth}")

    plan = base.grid
    main_2d = mapgen.bfs_distances(plan, base.start) >= 0  # the component start and goal live in
    main = np.broadcast_to(main_2d, (depth, size, size))
    rng = np.random.default_rng([seed, 3])  # independent of the floor plan's stream
    for _ in range(20):
        grid = np.repeat(plan[None], depth, axis=0)
        bars = _place_bars(grid, plan, main, rng, density=beam_density, height=height, max_len=max_len)
        sz = int(rng.choice(_free_levels(grid, *base.start)))
        gz = int(rng.choice(_free_levels(grid, *base.goal)))
        start, goal = (sz, *base.start), (gz, *base.goal)
        dist = bfs_distances3(grid, start)[goal]
        if 0 <= dist <= max_steps(size, depth):
            return Instance3(grid, start, goal, seed, {**params, "bars": len(bars)})
    raise RuntimeError(f"no valid plenum after 20 tries (size={size}, seed={seed}, depth={depth})")


# 3D curriculum. Numbers continue after mapgen.STAGES and never change meaning (docs/dev/00-rules.md).
# Floor plans copy the 2D stage's arguments, so stage 5 seed s is stage 2 seed s lifted (7 and 3 likewise).
_PLAN = {k: dict(mapgen.stage(k)["gen"]) for k in (2, 3)}
STAGES3: list[dict] = [
    {"stage": 5, "name": "flat16", "size": 16, "depth": 1, "gen": {**_PLAN[2]}},
    {"stage": 6, "name": "plenum16", "size": 16, "depth": 4, "gen": {**_PLAN[2], "beam_density": 0.12}},
    {"stage": 7, "name": "flat32", "size": 32, "depth": 1, "gen": {**_PLAN[3]}},
    {"stage": 8, "name": "plenum32", "size": 32, "depth": 4, "gen": {**_PLAN[3], "beam_density": 0.12}},
]


def stage(k: int) -> dict:
    return next(s for s in STAGES3 if s["stage"] == k)
