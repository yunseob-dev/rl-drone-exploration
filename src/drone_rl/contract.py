"""Shared contract of the drone exploration project. Owned by the orchestrator session (drone-orch).

Every constant, type, stage and path that the dev sessions share lives here; the prose is docs/dev/02-contracts.md.
Values tagged DRAFT or PLACEHOLDER are fixed later by measurement (docs/dev/05-work-plan.md, section 5):
read them from this module, never hard-code them. Nothing here computes sensing, generation or search.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

import numpy as np

from .core import EVAL_SEEDS, FREE, TRAIN_SEED_RANGE, VAL_SEEDS, WALL, repo_root
from .core3d import DIRS3, HYP_SEEDS, HYP_SEEDS_EXTRA, Z_DOWN, Z_UP, Cell3, in_bounds, is_free, manhattan, neighbor
from .mapgen3d import bfs_distances3

__all__ = [
    "A_LAND", "A_RETURN", "BATTERY_NORM", "SEL_A_RETURN", "SEL_FEATS", "SEL_K", "SEL_N_ACTIONS", "SEL_OBS_DIM", "SEL_REDECIDE", "CAND_FEATS", "CAND_K", "GAIN_NORM", "HL_N_ACTIONS", "HL_OBS_DIM", "BEAM_DEPTH", "CHECKPOINT_PCTS", "C_BATTERY", "DIRS3", "EVAL_RECORD_COLUMNS", "EVAL_SEEDS",
    "FAIL_BATTERY_OUT", "FREE", "HEIGHT_MAX", "HYP_SEEDS", "HYP_SEEDS_EXTRA", "K_BLOCKED", "K_FREE", "K_UNKNOWN",
    "LINTEL_DEPTH", "MAP_CHANNELS", "METHODS", "MIX_PREV", "N_ACTIONS", "N_MOVES", "OUTPUT_ROOT", "PRE_SEEDS",
    "PROMOTE_COVERAGE", "PROMOTE_RETURN_RATE", "PROMOTE_WINDOW", "R_REVEAL", "SEED_SETS", "SENSOR_RADIUS",
    "SIZE_MAX", "STAGES", "SUMMARY_KEYS", "TRAIN_LOG_COLUMNS", "TRAIN_SEED_RANGE", "VAL_SEEDS", "VEC_DIM", "VIEW", "WALL",
    "Z_DOWN", "Z_UP", "Building", "Cell3", "EpisodeRecord", "EpisodeTrace", "ExploreState", "Policy",
    "battery_for", "battery_ref", "bfs_distances3", "checkpoint_path", "eval_records_path", "exp_dir",
    "finish_building", "fixture_building", "in_bounds", "is_free", "manhattan", "neighbor", "parse_building",
    "passable", "record_name", "run_meta", "scene_dir", "stage", "train_log_path", "write_run_meta",
]

# --- The drone's own map. The true grid uses core.FREE = 0 / core.WALL = 1; never mix the two encodings.
K_UNKNOWN, K_FREE, K_BLOCKED = 0, 1, 2

# --- Actions: 0-5 move along DIRS3, 6 lands (legal only on the start cell).
N_MOVES = 6
A_LAND = 6
N_ACTIONS = 7

# --- High-level action (decision 24): the policy picks one of CAND_K frontier candidates or returns home.
# Moves are made by the macro controller (shortest path over known free cells), never by the network.
# Candidate slots: frontier cells c with P[c] >= 1, H[c] >= 0 and P[c] <= battery (no P + H check: the policy has
# to learn when to return; "ppo+shield" adds P + H <= battery), ranked like frontier.pick_best on the gainlos score
# (los_gain / P, ties: smaller P, then smaller cell tuple), best first; empty slots are zero and masked.
CAND_K = 8
A_RETURN = CAND_K  # high-level action CAND_K: go home along H and land; always legal
HL_N_ACTIONS = CAND_K + 1
CAND_FEATS = 10  # per slot: valid, P, H, margin, los_gain, ball_gain, los_gain/P, dz, dy, dx (02-contracts)
HL_OBS_DIM = CAND_K * CAND_FEATS + 8  # candidate block, then the primitive env's VEC_DIM vector unchanged
GAIN_NORM = 1000.0  # divides gain counts (a radius-6 ball holds 925 cells)

# --- Selection-only policy (decision 25, 02-contracts 12c). Return is decided by the rule, never by the policy:
# candidates are frontier cells with P >= 1, H >= 0 and P + H <= battery (frontier.candidates(shield=True)), ranked
# like gainlos, at most SEL_K; the return action is legal only when there is no candidate. The 12b constants above
# stay for the hl_* checkpoints.
SEL_K = 16
SEL_A_RETURN = SEL_K
SEL_N_ACTIONS = SEL_K + 1
SEL_FEATS = 13  # the 12b ten, then P / battery, (P + H) / battery, (los_gain / P) / max over this decision's slots
SEL_OBS_DIM = SEL_K * SEL_FEATS + 8  # candidate block, then the primitive env's VEC_DIM vector unchanged
SEL_REDECIDE = ("A", "B")  # A: target reached or no longer frontier; B: A, or the last move revealed a cell

# --- Space. DRAFT values are settled by EXP-01 / EXP-02.
SIZE_MAX = 32  # DRAFT: side of the largest building, used for normalisation
HEIGHT_MAX = 6  # FIXED after EXP-01 (decision 17): tallest building; sets the number of observation levels
SENSOR_RADIUS = 6  # DRAFT (EXP-02): Euclidean, in cells
LINTEL_DEPTH = 2  # FIXED after EXP-01: levels blocked above a door, counted from the ceiling (0 = no lintel)
BEAM_DEPTH = 2  # FIXED after EXP-01: beams block the top BEAM_DEPTH levels; shelves block the levels below them

# --- Observation. VIEW, VEC_DIM and HEIGHT_MAX fix the shapes; never changed once main training starts.
VIEW = 21
VEC_DIM = 8
MAP_CHANNELS = 3 * HEIGHT_MAX  # channel = 3 * z + c, with c: 0 free, 1 blocked, 2 unknown
BATTERY_NORM = 1024.0  # FIXED at 4-1 (decision 18): divides battery and return distance in the vector

# --- Battery and reward.
C_BATTERY = 0.6247  # FIXED by EXP-02 (median of 200 pre buildings, stage4): reference battery = C_BATTERY * floor_cells
R_REVEAL = 10.0  # DRAFT: an episode's reward sums to R_REVEAL * effective coverage

# --- Curriculum.
PROMOTE_WINDOW = 100
PROMOTE_RETURN_RATE = 0.8  # DRAFT
PROMOTE_COVERAGE = {1: 0.700, 2: 0.662, 3: 0.685}  # 4-1 (decision 18): 0.7 x nearest on the stage (EXP-02)
MIX_PREV = 0.2  # share of episodes drawn from the stage just below, after a promotion
CHECKPOINT_PCTS = (0, 25, 50, 100)  # percent of planned total timesteps

# --- Seeds. TRAIN / EVAL / VAL / HYP ranges are the ones of the pipe project (core, core3d).
# TRAIN_SEED_RANGE = (0, 1_000_000) is half-open: draw with rng.integers(*TRAIN_SEED_RANGE), never endpoint=True.
PRE_SEEDS = tuple(range(4_000_000, 4_000_200))  # pre-study measurements (EXP-01, EXP-02) only
SEED_SETS = {"eval": EVAL_SEEDS, "val": VAL_SEEDS, "hyp": HYP_SEEDS, "hypx": HYP_SEEDS_EXTRA, "pre": PRE_SEEDS}

FAIL_BATTERY_OUT = "battery_out"
METHODS = ("random", "nearest", "gain", "gainlos", "oracle", "ppo", "ppo+shield", "oracle_cand8", "oracle_cand16",
           "hl_first_a", "hl_first_b", "pred_feat", "pred_patch")
# "ppo" = the learned policy (high-level 12b or selection-only 12c, told apart by the observation shape).
# "oracle_cand<K>": EXP-04 diagnostic. "hl_first_<a|b>": EXP-05, always selection slot 0 with re-decision rule A / B.
# "pred_feat" / "pred_patch": EXP-06 diagnostic, highest predicted gain / P among the 12c candidates


@dataclass(frozen=True, eq=False)
class Building:
    """One true map. Build it with finish_building only, so the two counts in params are always there."""

    grid: np.ndarray  # (D, H, W) uint8 of FREE / WALL, H == W, read-only
    start: Cell3  # the charging pad, a free cell
    seed: int
    params: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.grid.shape[1])

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def n_reachable(self) -> int:
        """Free cells reachable from start over 6 directions: the denominator of coverage."""
        return int(self.params["n_reachable"])

    @property
    def floor_cells(self) -> int:
        """(y, x) columns holding at least one reachable free cell: the base of the reference battery."""
        return int(self.params["floor_cells"])


@dataclass(frozen=True, eq=False)
class ExploreState:
    """What env.state() hands to a policy. It never carries the true grid. Arrays are views: do not write."""

    known: np.ndarray  # (D, H, W) uint8 of K_UNKNOWN / K_FREE / K_BLOCKED
    reveal_step: np.ndarray  # (D, H, W) int32, step at which the cell was first seen (0 at reset), -1 if unknown
    dist_home: np.ndarray  # (D, H, W) int32, moves to start over known free cells, -1 if not reachable
    pos: Cell3
    start: Cell3
    battery: int  # remaining
    battery0: int  # at reset
    steps: int  # moves made so far


Policy = Callable[[dict, np.ndarray, ExploreState], int]  # policy(obs, mask, state) -> action


@dataclass
class EpisodeTrace:
    """One finished episode, as rollout.run_episode / rollout.replay return it."""

    building: Building
    battery0: int
    actions: list[int]
    cells: list[Cell3]  # the drone's cells, start first; len == moves + 1
    rewards: list[float]  # one per action
    coverage: list[float]  # per cell of `cells`; [0] is right after reset
    battery: list[int]  # per cell of `cells`; [0] == battery0
    dist_home: list[int]  # per cell of `cells`; [0] == 0
    reveal_step: np.ndarray  # the array at the end of the episode
    success: bool
    fail_reason: str | None  # None | FAIL_BATTERY_OUT
    decide_ms: float  # total time spent inside the policy


@dataclass
class EpisodeRecord:
    """One row of an evaluation CSV. Columns change only through the orchestrator (dev2 writes, dev3 reads)."""

    method: str  # one of METHODS
    run: str  # training run name; the method name for rule-based methods
    pct: int | None  # checkpoint percent for "ppo" / "ppo+shield"; None for rule-based methods
    family: str  # building family, e.g. "stage4"
    seed: int
    size: int
    height: int
    level: float | None  # battery level (multiple of the reference battery); None when given in moves
    battery0: int
    rep: int  # repetition index when one building is rolled several times; 0 otherwise
    sensor_radius: int  # radius the episode was run with (SENSOR_RADIUS unless a measurement overrides it)
    success: bool
    fail_reason: str | None
    steps: int  # moves made
    coverage: float  # at the end of the episode
    eff_coverage: float  # coverage when success, else 0.0
    battery_left: int
    n_reachable: int
    floor_cells: int
    home_dist_end: int  # return distance at the end
    returning_at_end: bool | None  # failures only: dist_home[-1] < dist_home[max(0, len - 6)]
    neg_margin_step: int | None  # first step with battery - dist_home < 0; None if it never happened
    mean_z: float  # mean height of the cells the drone was in
    decide_ms: float
    actions: list[int]  # JSON in the CSV; scenes replay it

    def to_row(self) -> dict:
        row = asdict(self)
        row["actions"] = json.dumps([int(a) for a in self.actions])
        return row

    @classmethod
    def from_row(cls, row: dict) -> EpisodeRecord:
        types = {f.name: f.type for f in fields(cls)}
        out = {}
        for k, v in row.items():
            if k == "actions":
                out[k] = [int(a) for a in (json.loads(v) if isinstance(v, str) else v)]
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

# Keys of evaluate.summarize(records) (dev2 writes, dev3 reads). Medians: steps over all episodes, battery_left
# over successful ones; coverage_success_mean and battery_left_median are None when nothing came back.
SUMMARY_KEYS = (
    "n", "n_success", "return_rate", "return_ci_low", "return_ci_high",  # Wilson 95% interval
    "eff_coverage_mean", "coverage_mean", "coverage_success_mean",
    "steps_median", "battery_left_median",
    "fail_returning", "fail_exploring",  # failures with returning_at_end True / False
)

# Keys of evaluate.paired_verdict(...). diffs is [(seed, policy eff_coverage - rule eff_coverage)] by seed.
VERDICT_KEYS = ("n", "mean_policy", "mean_rule", "mean_diff", "n_pos", "n_neg", "n_tie", "p", "verdict", "diffs")

TRAIN_LOG_COLUMNS = (
    "global_step",
    "episodes",
    "curriculum_stage",
    "size",
    "height",
    "return_rate",  # this and the four below: mean over the last PROMOTE_WINDOW episodes of the current stage
    "eff_coverage_mean",
    "coverage_mean",
    "ep_len_mean",
    "ep_reward_mean",
    "fps",
)


# --- Buildings.

def finish_building(grid: np.ndarray, start: Cell3, seed: int, params: dict | None = None) -> Building:
    """The only way to make a Building: checks the start cell and fills n_reachable and floor_cells."""
    grid = np.array(grid, dtype=np.uint8)
    if grid.ndim != 3 or grid.shape[1] != grid.shape[2]:
        raise ValueError(f"grid must be (D, H, W) with H == W, got {grid.shape}")
    if not np.isin(grid, (FREE, WALL)).all():
        raise ValueError("grid may only hold FREE and WALL")
    start = (int(start[0]), int(start[1]), int(start[2]))
    if not in_bounds(grid, start) or grid[start] != FREE:
        raise ValueError(f"start {start} must be a free cell inside the grid")
    reach = bfs_distances3(grid, start) >= 0
    grid.setflags(write=False)
    counts = {"n_reachable": int(reach.sum()), "floor_cells": int(reach.any(axis=0).sum())}
    return Building(grid, start, int(seed), {**(params or {}), **counts})


def parse_building(layers, seed: int = -1) -> Building:
    """layers[z] (z = 0 is the floor) are rows of '#' wall, '.' free, 'S' start; exactly one S overall."""
    if len({len(layer) for layer in layers}) != 1 or len({len(row) for layer in layers for row in layer}) != 1:
        raise ValueError("every level needs the same rows and every row the same width")
    grid = np.array([[[WALL if ch == "#" else FREE for ch in row] for row in layer] for layer in layers],
                    dtype=np.uint8)
    hits = [(z, y, x) for z, layer in enumerate(layers) for y, row in enumerate(layer)
            for x, ch in enumerate(row) if ch == "S"]
    if len(hits) != 1:
        raise ValueError(f"want exactly one 'S', found {len(hits)}")
    return finish_building(grid, hits[0], seed, {"source": "fixture"})


# 8 x 8 x 4. A full-height wall on row 5 with one door at x = 6: the door is open on levels 0-1 and closed by
# a lintel on levels 2-3. A shelf (row 2, x = 2..4, levels 0-1) and a desk (row 7, x = 1..3, level 1 only, so the
# cells under it are free but hidden from above). 217 reachable free cells over 57 floor columns.
_OPEN = ("........",) * 8
_FIXTURE_LAYERS = (
    ("S.......", "........", "..###...", "........", "........", "######.#", "........", "........"),
    ("........", "........", "..###...", "........", "........", "######.#", "........", ".###...."),
    _OPEN[:5] + ("########",) + _OPEN[:2],
    _OPEN[:5] + ("########",) + _OPEN[:2],
)


def fixture_building() -> Building:
    """Small hand-made building for tests and for work done before the generator is merged."""
    return parse_building(_FIXTURE_LAYERS)


def passable(known: np.ndarray) -> np.ndarray:
    """The drone's map as a FREE / WALL grid for path finding: only K_FREE cells are free."""
    return np.where(np.asarray(known) == K_FREE, FREE, WALL).astype(np.uint8)


# --- Battery.

def battery_ref(building: Building) -> int:
    """Reference battery of a building, in moves."""
    return max(1, round(C_BATTERY * building.floor_cells))


def battery_for(building: Building, level: float) -> int:
    """Battery for a level given as a multiple of the reference battery."""
    return max(1, round(level * battery_ref(building)))


# --- Curriculum stages. Numbers and names are fixed; a new stage is appended as 5. `gen` goes to
# building.generate (floor-plan arguments of the pipe project's stages 1-3 plus furniture_density, FIXED after EXP-01).
# `levels` is the (low, high) interval the battery level is drawn from uniformly.
_ROOMS32 = {"doors_per_wall": 2, "min_room": 9, "obstacle_density": 0.02, "furniture_density": 0.12}
STAGES: list[dict] = [
    {"stage": 1, "name": "open16", "size": 16, "height": 4, "levels": (1.5, 1.5),
     "gen": {"doors_per_wall": 2, "min_room": 16, "obstacle_density": 0.03, "furniture_density": 0.06}},
    {"stage": 2, "name": "rooms16", "size": 16, "height": 4, "levels": (0.5, 1.5),
     "gen": {"doors_per_wall": 3, "min_room": 7, "obstacle_density": 0.02, "furniture_density": 0.12}},
    {"stage": 3, "name": "rooms32", "size": 32, "height": 6, "levels": (1.0, 1.5), "gen": dict(_ROOMS32)},
    {"stage": 4, "name": "rooms32_tight", "size": 32, "height": 6, "levels": (0.25, 1.0), "gen": dict(_ROOMS32)},
]


def stage(k: int) -> dict:
    for s in STAGES:
        if s["stage"] == k:
            return s
    raise KeyError(f"no stage {k}")


# --- Artifacts. outputs/ is tracked in git: every cloud session writes to its own checkout's outputs/ and commits
# what it made (docs/dev/00-rules.md, "산출물"). repo_root sees through .worktrees/; DRONE_RL_OUTPUT overrides.
OUTPUT_ROOT = Path(os.environ.get("DRONE_RL_OUTPUT", repo_root() / "outputs"))


def checkpoint_path(run: str, pct: int) -> Path:
    return OUTPUT_ROOT / "checkpoints" / run / f"ckpt_p{pct:03d}.zip"


def train_log_path(run: str) -> Path:
    return OUTPUT_ROOT / "logs" / run / "train.csv"


def eval_records_path(name: str) -> Path:
    return OUTPUT_ROOT / "eval" / name / "records.csv"


def exp_dir(name: str) -> Path:
    return OUTPUT_ROOT / "exp" / name


def scene_dir(name: str) -> Path:
    return OUTPUT_ROOT / "scenes" / name


# --- Reproduction record. Every training run, measurement and scene folder gets a meta.json next to what it
# made, so the same result can be made again elsewhere (docs/dev/00-rules.md, "산출물").

def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", "-C", str(repo_root()), *args], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def run_meta(**extra) -> dict:
    """Commit, dirty flag, command line, versions and machine; `extra` holds the run's own arguments and seeds."""
    versions = {}
    for mod in ("numpy", "gymnasium", "torch", "stable_baselines3", "sb3_contrib", "matplotlib"):
        m = sys.modules.get(mod)
        if m is not None:
            versions[mod] = getattr(m, "__version__", "?")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # code only: tracked artifacts under outputs/ are rewritten by runs and do not make the code dirty
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)outputs")),
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "versions": versions,
        "machine": {"platform": platform.platform(), "cpus": os.cpu_count()},
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }


def write_run_meta(directory: Path, **extra) -> Path:
    """Write run_meta(**extra) to directory/meta.json (directory is created) and return the path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "meta.json"
    path.write_text(json.dumps(run_meta(**extra), ensure_ascii=False, indent=2, default=str) + "\n")
    return path


# --- Names of evaluation records (docs/dev/02-contracts.md, section 9). One function so that dev2 (writes) and
# dev3 (reads) never disagree.

def record_name(method: str, run: str | None, family: str, seedset: str, battery: str, *,
                pct: int | None = None, sensor_radius: int | None = None) -> str:
    """<base>[_shield][_p<pct>]_<family>_<seedset>_<battery>[_r<radius>].

    base is `run` for "ppo" / "ppo+shield" and the method name otherwise. battery is a spec: "L0.25" becomes
    "L0250" (level x 1000, 4 digits), "B120" stays "B120". The radius part appears only when it differs from
    SENSOR_RADIUS.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    learned = method in ("ppo", "ppo+shield")
    if learned and (not run or pct is None):
        raise ValueError(f"{method} needs a run and a checkpoint percent")
    if not learned and pct is not None:
        raise ValueError(f"{method} has no checkpoint percent")
    if seedset not in SEED_SETS:
        raise ValueError(f"unknown seed set {seedset!r}")
    if battery.startswith("L"):
        tag = f"L{round(float(battery[1:]) * 1000):04d}"
    elif battery.startswith("B") and battery[1:].isdigit():
        tag = f"B{int(battery[1:])}"
    else:
        raise ValueError(f"bad battery spec {battery!r}")
    parts = [run if learned else method]
    if method == "ppo+shield":
        parts.append("shield")
    if pct is not None:
        parts.append(f"p{int(pct):03d}")
    parts += [family, seedset, tag]
    if sensor_radius is not None and int(sensor_radius) != SENSOR_RADIUS:
        parts.append(f"r{int(sensor_radius)}")
    return "_".join(parts)
