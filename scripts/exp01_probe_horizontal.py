"""Probe (decision material, not the generator): how far wide horizontal structures lower one-altitude visibility.

Requested by drone-orch after EXP-01 landed on row 6 of section 10. building.py is NOT changed: each variant
post-processes a floor-v1 building (32 x 32, stage-3 floor plan, density 12 %, lintel 2) and keeps the rules of
the generator in spirit: no structure on door cells, cells beside doors or the start column, no sealed column,
no split of the reachable space (same test as building.py). Visibility is the EXP-01 measure 3-4 at radius 6.

Variants
  base       floor-v1 as is
  plates     wide desks: rectangles 3-6 x 3-6 blocking level 1 only (space under them hidden from above)
  slabs      partial floors: rectangles 3-6 x 3-6 blocking level height // 2
  high       high openings: every door is open only on its top `HIGH_OPEN` levels (lower door cells blocked)
  slabs+high both

Footprint target for plates / slabs: AREA x floor_cells. Results: outputs/exp/exp01_env-speed-and-3d-check/
probe_horizontal.csv (seed, height, variant, area, z, visible_ratio, n_reachable).

    uv run python scripts/exp01_probe_horizontal.py --buildings 20
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drone_rl import contract as c
from drone_rl import mapgen
from drone_rl.building import _reach

from measure_env import EXP, VIS_RADIUS, _building, _plan_args
from drone_rl.sensor import ray_table, visible

AREAS = (0.12, 0.24, 0.40, 0.60, 0.80)
HIGH_OPEN = 2
STREAM = 11  # probe rng: default_rng([seed, STREAM]); independent of the generator's streams
COLS = ("seed", "height", "variant", "area", "achieved", "z", "visible_ratio", "n_reachable")


def _beside(doors):
    b = np.zeros_like(doors)
    b[1:] |= doors[:-1]
    b[:-1] |= doors[1:]
    b[:, 1:] |= doors[:, :-1]
    b[:, :-1] |= doors[:, 1:]
    return b


def _rects(grid, start, cand, level, area, rng) -> float:
    """Place rectangles blocking `level` until their footprint reaches area x floor_cells (in place).

    Returns the footprint actually placed / floor_cells (the draws can run out before the target)."""
    size = grid.shape[1]
    free = grid == c.FREE
    reach = _reach(free, start)
    floor = int(reach.any(axis=0).sum())
    target = round(area * floor)
    used = np.zeros((size, size), dtype=bool)
    cells = np.argwhere(cand)
    placed = 0
    for _ in range(50 * max(target, 1)):
        if placed >= target or len(cells) == 0:
            break
        y, x = (int(v) for v in cells[rng.integers(len(cells))])
        h, w = (int(v) for v in rng.integers(3, 7, size=2))
        y0, x0 = max(0, y - h // 2), max(0, x - w // 2)
        ys, xs = slice(y0, min(size, y0 + h)), slice(x0, min(size, x0 + w))
        if not (cand[ys, xs].all() and not used[ys, xs].any()):
            continue
        trial = free.copy()
        trial[level, ys, xs] = False
        if not trial[:, ys, xs].any(axis=0).all():
            continue
        newly = int((free[level, ys, xs] & ~trial[level, ys, xs]).sum())
        nr = _reach(trial, start)
        if int(nr.sum()) < int(reach.sum()) - newly:
            continue
        free, reach = trial, nr
        used[ys, xs] = True
        placed += int(used[ys, xs].sum())
    grid[~free] = c.WALL
    return placed / floor


def _variant(seed, height, variant, area):
    b = _building(32, height, 3, seed)
    _, doors = mapgen.generate_with_doors(32, seed, **_plan_args(3))
    grid = np.array(b.grid)
    start = b.start
    doors = doors.copy()
    doors[start[1], start[2]] = False  # never close the start column
    if "high" in variant:
        grid[: height - HIGH_OPEN, doors] = c.WALL  # lower door cells closed, top HIGH_OPEN open
        grid[height - HIGH_OPEN:, doors] = c.FREE
    rng = np.random.default_rng([seed, STREAM])
    cand = (grid[0] == c.FREE) & (grid.min(axis=0) == c.FREE) & ~doors & ~_beside(doors)  # columns free top to bottom
    cand[start[1], start[2]] = False
    achieved = 0.0
    if variant == "plates":
        achieved = _rects(grid, start, cand, 1, area, rng)
    elif variant.startswith("slabs"):
        achieved = _rects(grid, start, cand, height // 2, area, rng)
    return c.finish_building(grid, start, seed, {"probe": variant}), achieved


def _one(job):
    seed, height, variant, area = job
    b, achieved = _variant(seed, height, variant, area)
    table = ray_table(VIS_RADIUS)
    reach = c.bfs_distances3(b.grid, b.start) >= 0
    out = []
    for z in range(height):
        seen = np.zeros(b.grid.shape, dtype=bool)
        for y, x in np.argwhere(reach[z]).tolist():
            v = visible(b.grid, (z, y, x), table)
            seen[v[:, 0], v[:, 1], v[:, 2]] = True
        out.append({"seed": seed, "height": height, "variant": variant, "area": area,
                    "achieved": round(achieved, 4), "z": z,
                    "visible_ratio": round(int((seen & reach).sum()) / b.n_reachable, 6),
                    "n_reachable": b.n_reachable})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--buildings", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    seeds = c.PRE_SEEDS[: args.buildings]
    jobs = []
    for h in (6, 8):
        for s in seeds:
            jobs.append((s, h, "base", 0.0))
            jobs.append((s, h, "high", 0.0))
            for a in AREAS:
                for v in ("plates", "slabs", "slabs+high"):
                    jobs.append((s, h, v, a))
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for part in ex.map(_one, jobs, chunksize=4):
            rows.extend(part)
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "probe_horizontal.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    meta = c.run_meta(seeds=f"PRE_SEEDS[:{args.buildings}]", radius=VIS_RADIUS, areas=AREAS, high_open=HIGH_OPEN)
    (out / "meta_probe_horizontal.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
