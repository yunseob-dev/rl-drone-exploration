"""Shared contract for all modules. Owned by the orchestrator session; request changes by message."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

Cell = tuple[int, int]  # (y, x)

FREE, WALL = 0, 1
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
NO_DIR = -1
DIRS: tuple[Cell, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

R_GOAL = 10.0
# Step and bend were 5x smaller at first; the bend signal drowned under the goal reward (docs/plan/05-rl-definition.md).
R_STEP = -0.05
R_BEND = -0.25
R_CLOSER = 0.1
R_FARTHER = -0.1
R_FAIL = 0.0
STEP_COST = 1.0
# The A* answer key must weigh a bend against a step exactly as the reward does.
BEND_COST = R_BEND / R_STEP

VIEW = 21
MAX_STEPS_FACTOR = 4

TRAIN_SEED_RANGE = (0, 1_000_000)
EVAL_SEEDS = tuple(range(1_000_000, 1_000_050))
# Choose settings and checkpoints on VAL_SEEDS; EVAL_SEEDS are reported once and never used to pick.
VAL_SEEDS = tuple(range(2_000_000, 2_000_050))

FAIL_DEAD_END = "dead_end"  # no legal move left
FAIL_BLOCKED = "blocked"  # legal moves remain, but the pipe has cut every route to the goal
FAIL_MAX_STEPS = "max_steps"
FAIL_REASONS = (FAIL_DEAD_END, FAIL_BLOCKED, FAIL_MAX_STEPS)


@dataclass(frozen=True, eq=False)
class Instance:
    grid: np.ndarray  # (H, W) uint8 of FREE / WALL, square
    start: Cell
    goal: Cell
    seed: int
    params: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.grid.shape[0])


@dataclass(frozen=True)
class PathResult:
    cells: list[Cell] | None  # start..goal inclusive, None when unreachable
    length: int | None  # number of moves
    bends: int | None
    cost: float | None  # length * STEP_COST + bends * BEND_COST
    expanded: int = 0
    time_ms: float = 0.0


@dataclass(frozen=True, eq=False)
class AgentState:
    instance: Instance
    pos: Cell
    prev_dir: int  # NO_DIR before the first move
    visited: np.ndarray  # (H, W) bool, includes start and current cell
    step: int


def in_bounds(grid: np.ndarray, c: Cell) -> bool:
    return 0 <= c[0] < grid.shape[0] and 0 <= c[1] < grid.shape[1]


def is_free(grid: np.ndarray, c: Cell) -> bool:
    return in_bounds(grid, c) and grid[c] == FREE


def neighbor(c: Cell, d: int) -> Cell:
    return (c[0] + DIRS[d][0], c[1] + DIRS[d][1])


def move_dir(a: Cell, b: Cell) -> int:
    return DIRS.index((b[0] - a[0], b[1] - a[1]))


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def count_bends(cells: list[Cell]) -> int:
    dirs = [move_dir(a, b) for a, b in zip(cells, cells[1:])]
    return sum(d1 != d2 for d1, d2 in zip(dirs, dirs[1:]))


def path_cost(cells: list[Cell]) -> float:
    return (len(cells) - 1) * STEP_COST + count_bends(cells) * BEND_COST


def path_result(cells: list[Cell] | None, expanded: int = 0, time_ms: float = 0.0) -> PathResult:
    if cells is None:
        return PathResult(None, None, None, None, expanded, time_ms)
    return PathResult(list(cells), len(cells) - 1, count_bends(cells), path_cost(cells), expanded, time_ms)


def validate_path(grid: np.ndarray, cells: list[Cell], start: Cell, goal: Cell) -> bool:
    if not cells or cells[0] != start or cells[-1] != goal or len(set(cells)) != len(cells):
        return False
    if not all(is_free(grid, c) for c in cells):
        return False
    return all(manhattan(a, b) == 1 for a, b in zip(cells, cells[1:]))


def max_steps(size: int) -> int:
    return size * MAX_STEPS_FACTOR


def parse_map(rows: tuple[str, ...] | list[str], seed: int = -1) -> Instance:
    """'#' wall, '.' free, 'S' start, 'G' goal."""
    grid = np.array([[WALL if ch == "#" else FREE for ch in row] for row in rows], dtype=np.uint8)
    find = lambda ch: next((y, x) for y, row in enumerate(rows) for x, v in enumerate(row) if v == ch)
    return Instance(grid, find("S"), find("G"), seed, {"source": "fixture"})


FIXTURE_ROWS = (
    "S.........",
    "..........",
    "####.#####",
    "..........",
    "..##......",
    "..##..###.",
    "......#...",
    "#####.#.##",
    "..........",
    ".........G",
)


def fixture_instance() -> Instance:
    return parse_map(FIXTURE_ROWS)


# --- Artifacts. Ignored files do not travel through merges, so every session writes to the main tree.

def repo_root() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root.parents[1] if root.parent.name == ".worktrees" else root


OUTPUT_ROOT = Path(os.environ.get("PIPE_RL_OUTPUT", repo_root() / "outputs"))
CHECKPOINT_PCTS = (0, 25, 50, 100)  # percent of planned total timesteps


def checkpoint_path(run: str, pct: int) -> Path:
    return OUTPUT_ROOT / "checkpoints" / run / f"ckpt_p{pct:03d}.zip"


def train_log_path(run: str) -> Path:
    return OUTPUT_ROOT / "logs" / run / "train.csv"


def eval_records_path(run: str) -> Path:
    return OUTPUT_ROOT / "eval" / run / "records.csv"


def scene_dir(name: str) -> Path:
    return OUTPUT_ROOT / "scenes" / name


TRAIN_LOG_COLUMNS = (
    "global_step",
    "episodes",
    "success_rate",  # rolling mean over the last 100 episodes
    "ep_reward_mean",
    "ep_len_mean",
    "curriculum_stage",
    "grid_size",
)


@dataclass
class EpisodeRecord:
    method: str  # "ppo" | "qlearning" | "random"
    run: str
    size: int
    seed: int
    success: bool
    fail_reason: str | None
    steps: int
    length: int | None  # None when not successful
    bends: int | None
    cost: float | None
    opt_length: int  # A* answer key (bend-aware)
    opt_bends: int
    opt_cost: float
    shortest_length: int  # length-only shortest path (BFS)
    cost_ratio: float | None  # cost / opt_cost, >= 1
    decide_ms: float  # total policy decision time for the episode
    astar_ms: float
    path: list[Cell]  # cells actually visited, start first

    def to_row(self) -> dict:
        row = asdict(self)
        row["path"] = json.dumps([list(c) for c in self.path])
        return row

    @classmethod
    def from_row(cls, row: dict) -> EpisodeRecord:
        types = {f.name: f.type for f in fields(cls)}
        out = {}
        for k, v in row.items():
            if k == "path":
                out[k] = [tuple(c) for c in json.loads(v)]
            elif v in ("", None) or (isinstance(v, float) and np.isnan(v)):
                out[k] = None
            elif "bool" in types[k]:
                out[k] = v in (True, "True", "true", 1, "1")
            elif "int" in types[k]:
                out[k] = int(float(v))
            elif "float" in types[k]:
                out[k] = float(v)
            else:
                out[k] = v
        return cls(**out)


EVAL_RECORD_COLUMNS = tuple(f.name for f in fields(EpisodeRecord))
