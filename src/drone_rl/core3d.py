"""3D contract (ceiling plenum): space, directions and path helpers. Owned by the orchestrator session.

Function names mirror core. A depth-1 space behaves exactly like a 2D plan (docs/dev/00-rules.md, 높이 1칸 = 2D).
Types, costs and rewards not defined here come from core unchanged (PathResult, AgentState, STEP_COST, R_*).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core import FREE, MAX_STEPS_FACTOR, NO_DIR, STEP_COST, BEND_COST, WALL, Instance, PathResult

__all__ = [
    "BEND_COST", "Cell3", "DEPTH_MAX", "DIRS3", "FREE", "HYP_SEEDS", "HYP_SEEDS_EXTRA", "Instance3", "NO_DIR",
    "STEP_COST", "VIEW_Z", "WALL", "Z_DOWN", "Z_UP", "count_bends", "fixture_instance", "in_bounds", "is_free",
    "lift", "manhattan", "max_steps", "move_dir", "neighbor", "parse_map3", "path_cost", "path_result",
    "validate_path",
]

Cell3 = tuple[int, int, int]  # (z, y, x), z = 0 is the bottom

UP, DOWN, LEFT, RIGHT, Z_UP, Z_DOWN = 0, 1, 2, 3, 4, 5
# 0-3 mean exactly what core.DIRS means; core.DIRS itself never grows (generator and A* iterate it).
DIRS3: tuple[Cell3, ...] = ((0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0))

DEPTH_MAX = 4  # fixed 2026-11-27 after the 16x16x4 smoke run (docs/dev/3d/IMPLEMENTATION_REPORT.md)
VIEW_Z = 3  # levels seen above and below; sets the observation size, so never changed after main training starts

HYP_SEEDS = tuple(range(3_000_000, 3_000_200))  # hypothesis test; same numbers as the 2D "200 new plans"
HYP_SEEDS_EXTRA = tuple(range(3_000_200, 3_001_000))  # used once, only when the verdict is deferred


@dataclass(frozen=True, eq=False)
class Instance3:
    grid: np.ndarray  # (D, H, W) uint8 of FREE / WALL, H == W
    start: Cell3
    goal: Cell3
    seed: int
    params: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.grid.shape[1])

    @property
    def depth(self) -> int:
        return int(self.grid.shape[0])


def in_bounds(grid: np.ndarray, c: Cell3) -> bool:
    return 0 <= c[0] < grid.shape[0] and 0 <= c[1] < grid.shape[1] and 0 <= c[2] < grid.shape[2]


def is_free(grid: np.ndarray, c: Cell3) -> bool:
    return in_bounds(grid, c) and grid[c] == FREE


def neighbor(c: Cell3, d: int) -> Cell3:
    dz, dy, dx = DIRS3[d]
    return (c[0] + dz, c[1] + dy, c[2] + dx)


def move_dir(a: Cell3, b: Cell3) -> int:
    return DIRS3.index((b[0] - a[0], b[1] - a[1], b[2] - a[2]))


def manhattan(a: Cell3, b: Cell3) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


def count_bends(cells: list[Cell3]) -> int:
    """Every heading change is one bend, horizontal<->vertical included."""
    dirs = [move_dir(a, b) for a, b in zip(cells, cells[1:])]
    return sum(d1 != d2 for d1, d2 in zip(dirs, dirs[1:]))


def path_cost(cells: list[Cell3]) -> float:
    return (len(cells) - 1) * STEP_COST + count_bends(cells) * BEND_COST


def path_result(cells: list[Cell3] | None, expanded: int = 0, time_ms: float = 0.0) -> PathResult:
    if cells is None:
        return PathResult(None, None, None, None, expanded, time_ms)
    return PathResult(list(cells), len(cells) - 1, count_bends(cells), path_cost(cells), expanded, time_ms)


def validate_path(grid: np.ndarray, cells: list[Cell3], start: Cell3, goal: Cell3) -> bool:
    if not cells or cells[0] != start or cells[-1] != goal or len(set(cells)) != len(cells):
        return False
    if not all(is_free(grid, c) for c in cells):
        return False
    return all(manhattan(a, b) == 1 for a, b in zip(cells, cells[1:]))


def max_steps(size: int, depth: int) -> int:
    """Equals core.max_steps(size) at depth 1. Fixed 2026-11-27 (140 steps on 32x32x4)."""
    return (size + depth - 1) * MAX_STEPS_FACTOR


def lift(instance: Instance) -> Instance3:
    """A 2D plan as a depth-1 space: (y, x) -> (0, y, x)."""
    grid = np.asarray(instance.grid, dtype=np.uint8)[None].copy()
    start = (0, int(instance.start[0]), int(instance.start[1]))
    goal = (0, int(instance.goal[0]), int(instance.goal[1]))
    return Instance3(grid, start, goal, instance.seed, {**instance.params, "depth": 1, "lifted": True})


def parse_map3(layers: list[list[str]] | tuple[tuple[str, ...], ...], seed: int = -1) -> Instance3:
    """layers[z] (z = 0 bottom) are rows of '#' wall, '.' free, 'S' start, 'G' goal; one S and one G overall."""
    grid = np.array([[[WALL if ch == "#" else FREE for ch in row] for row in layer] for layer in layers],
                    dtype=np.uint8)
    if len({len(layer) for layer in layers}) != 1 or len({len(row) for layer in layers for row in layer}) != 1:
        raise ValueError("every layer needs the same rows and every row the same width")

    def find(ch: str) -> Cell3:
        hits = [(z, y, x) for z, layer in enumerate(layers) for y, row in enumerate(layer)
                for x, v in enumerate(row) if v == ch]
        if len(hits) != 1:
            raise ValueError(f"want exactly one {ch!r}, found {len(hits)}")
        return hits[0]

    return Instance3(grid, find("S"), find("G"), seed, {"source": "fixture3d", "depth": len(layers)})


# Two levels, 8x8. A beam ('#' on level 1 row 3) and a duct ('#' on level 0 row 3) cross the room, so the
# straight route along x = 0 needs a climb; the full-height wall on row 5 leaves one door at x = 6.
FIXTURE_LAYERS = (
    (
        "S.......",
        "........",
        "........",
        "#####...",
        "........",
        "######.#",
        "........",
        "........",
    ),
    (
        "........",
        "........",
        "........",
        ".....###",
        "........",
        "######.#",
        "........",
        "G.......",
    ),
)


def fixture_instance() -> Instance3:
    return parse_map3(FIXTURE_LAYERS)
