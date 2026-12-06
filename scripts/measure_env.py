"""EXP-01 measurement: environment speed and one-altitude visibility.

Design: docs/research/03.Experiments/EXP-01_env-speed-and-3d-check/00_실험_설계.md (sections 5, 7, 9).
Outputs go to exp_dir("exp01_env-speed-and-3d-check"): speed.csv, visibility.csv, meta.json.

    uv run python scripts/measure_env.py --part speed
    uv run python scripts/measure_env.py --part visibility --workers 4

Speed: one DroneExploreEnv, rollout.random_policy (masked), battery L1.5, buildings in PRE_SEEDS order, reset to
the next building whenever an episode ends; steps_per_sec counts env.reset and env.step time (building
generation is done beforehand and reported separately in gen_ms_mean of meta.json). The per-step breakdown
(sense / home / obs / mask) comes from a second, instrumented pass over the same buildings.
Visibility: for each altitude z, union of the free cells visible from every reachable free cell at z, divided by
n_reachable (the path to that altitude is ignored). The sensor is a LiDAR-like line-of-sight computation on the
voxel grid (simulated).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drone_rl import contract as c
from drone_rl import env as env_mod
from drone_rl.building import generate
from drone_rl.env import DroneExploreEnv
from drone_rl.rollout import random_policy
from drone_rl.sensor import ray_table, visible

EXP = "exp01_env-speed-and-3d-check"
# Conditions of the design, section 5.
SIZES = ((16, 4, 2), (32, 6, 3), (32, 8, 3))  # (size, height, stage whose floor-plan arguments are used)
RADII = (4, 6, 8)
SPEED_DENSITY = 0.12
DENSITIES = (0.06, 0.12, 0.24)
LINTELS = (c.LINTEL_DEPTH, 0)  # with / without the lintel over doors
VIS_SIZES = ((32, 6, 3), (32, 8, 3))
VIS_RADIUS = 6
LEVEL = 1.5
SPEED_COLS = ("size", "height", "sensor_radius", "steps", "seconds", "steps_per_sec", "reset_ms_mean", "sense_ms",
              "home_ms", "obs_ms", "mask_ms")
VIS_COLS = ("seed", "size", "height", "furniture_density", "lintel_depth", "z", "visible_ratio")


def _plan_args(k: int) -> dict:
    return {key: v for key, v in c.stage(k)["gen"].items() if key != "furniture_density"}


def _building(size, height, k, seed, density=SPEED_DENSITY, lintel=c.LINTEL_DEPTH) -> c.Building:
    return generate(size, seed, height=height, furniture_density=density, lintel_depth=lintel, **_plan_args(k))


def _roll(env, buildings, steps, seed):
    """Random policy for `steps` steps; returns (seconds, reset_seconds_list)."""
    pol = random_policy(seed)
    cyc = itertools.cycle(buildings)
    resets = []
    done = 0
    t_start = time.perf_counter()
    while done < steps:
        b = next(cyc)
        t0 = time.perf_counter()
        obs, _ = env.reset(options={"building": b, "battery": c.battery_for(b, LEVEL)})
        resets.append(time.perf_counter() - t0)
        while done < steps:
            mask = env.action_masks()
            obs, _, term, _, _ = env.step(pol(obs, mask, env.state()))
            done += 1
            if term:
                break
    return time.perf_counter() - t_start, resets


class _Timer:
    def __init__(self):
        self.t = {"sense": 0.0, "home": 0.0, "obs": 0.0, "mask": 0.0}

    def wrap(self, key, fn):
        def inner(*a, **kw):
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            self.t[key] += time.perf_counter() - t0
            return out
        return inner


def _breakdown(env, buildings, steps, seed):
    """Per-step mean ms of reveal, HomeField.update, observation and action mask (instrumented pass)."""
    timer = _Timer()
    orig_reveal = env_mod.reveal
    env_mod.reveal = timer.wrap("sense", orig_reveal)
    env._home.update = timer.wrap("home", env._home.update)
    env._obs = timer.wrap("obs", env._obs)
    env.action_masks = timer.wrap("mask", env.action_masks)
    try:
        _roll(env, buildings, steps, seed)
    finally:
        env_mod.reveal = orig_reveal
    return {k: v * 1000.0 / steps for k, v in timer.t.items()}


def measure_speed(steps: int, breakdown_steps: int, n_buildings: int) -> tuple[list[dict], dict]:
    rows, gen = [], {}
    for size, height, k in SIZES:
        t0 = time.perf_counter()
        buildings = [_building(size, height, k, s) for s in c.PRE_SEEDS[:n_buildings]]
        gen[f"{size}x{size}x{height}"] = (time.perf_counter() - t0) * 1000.0 / len(buildings)
        for r in RADII:
            env = DroneExploreEnv(sensor_radius=r, height_max=max(height, c.HEIGHT_MAX))
            _roll(env, buildings[:2], 2000, 0)  # warm-up (ray table, caches)
            secs, resets = _roll(env, buildings, steps, 0)
            parts = _breakdown(DroneExploreEnv(sensor_radius=r, height_max=max(height, c.HEIGHT_MAX)),
                               buildings, breakdown_steps, 1)
            row = {"size": size, "height": height, "sensor_radius": r, "steps": steps, "seconds": round(secs, 3),
                   "steps_per_sec": round(steps / secs, 1), "reset_ms_mean": round(float(np.mean(resets)) * 1000, 4),
                   "sense_ms": round(parts["sense"], 5), "home_ms": round(parts["home"], 5),
                   "obs_ms": round(parts["obs"], 5), "mask_ms": round(parts["mask"], 5)}
            print(row, flush=True)
            rows.append(row)
    return rows, gen


def _visibility_one(job) -> list[dict]:
    seed, size, height, k, density, lintel = job
    b = _building(size, height, k, seed, density, lintel)
    table = ray_table(VIS_RADIUS)
    reach = c.bfs_distances3(b.grid, b.start) >= 0
    out = []
    for z in range(height):
        seen = np.zeros(b.grid.shape, dtype=bool)
        for y, x in np.argwhere(reach[z]).tolist():
            v = visible(b.grid, (z, y, x), table)
            seen[v[:, 0], v[:, 1], v[:, 2]] = True
        ratio = int((seen & reach).sum()) / b.n_reachable
        out.append({"seed": seed, "size": size, "height": height, "furniture_density": density,
                    "lintel_depth": lintel, "z": z, "visible_ratio": round(ratio, 6)})
    return out


def measure_visibility(n_buildings: int, workers: int) -> list[dict]:
    jobs = [(s, size, height, k, d, ld) for size, height, k in VIS_SIZES for d in DENSITIES for ld in LINTELS
            for s in c.PRE_SEEDS[:n_buildings]]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, part in enumerate(ex.map(_visibility_one, jobs, chunksize=8)):
            rows.extend(part)
            if (i + 1) % 200 == 0:
                print(f"visibility {i + 1}/{len(jobs)}", flush=True)
    return rows


def _write(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("speed", "visibility", "all"), default="all")
    ap.add_argument("--steps", type=int, default=100_000, help="steps per speed condition (design: 100,000)")
    ap.add_argument("--breakdown-steps", type=int, default=20_000)
    ap.add_argument("--buildings", type=int, default=len(c.PRE_SEEDS), help="PRE_SEEDS used (design: 200)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = c.exp_dir(EXP)
    meta = {"part": args.part, "steps": args.steps, "breakdown_steps": args.breakdown_steps,
            "buildings": args.buildings, "seeds": f"PRE_SEEDS[:{args.buildings}]", "level": LEVEL,
            "policy": "rollout.random_policy(0)"}
    if args.part in ("speed", "all"):
        rows, gen = measure_speed(args.steps, args.breakdown_steps, args.buildings)
        _write(out / "speed.csv", SPEED_COLS, rows)
        meta["gen_ms_mean"] = gen
    if args.part in ("visibility", "all"):
        rows = measure_visibility(args.buildings, args.workers)
        _write(out / "visibility.csv", VIS_COLS, rows)
        meta["visibility_radius"] = VIS_RADIUS
    c.write_run_meta(out, **meta)


if __name__ == "__main__":
    main()
