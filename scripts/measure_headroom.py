"""EXP-02: how far the rule-based baselines get, and the headroom to the map-aware oracle.

Design: docs/research/03.Experiments/EXP-02_baseline-headroom/00_실험_설계.md (sections 3, 5, 9 and 10).
Results go to contract.exp_dir("exp02_baseline-headroom"); per-episode records to eval_records_path(record_name(...)).
Buildings are the `pre` seed set only. Work is split by building over --workers processes; records come back in
seed order and equal a one-process run (except the timing column decide_ms).

Three steps, run in this order (docs/dev/dev2-baseline-eval.md, task 4):

    # 2-4a: C_BATTERY only. Then stop and report; the orchestrator writes the median into contract.C_BATTERY.
    uv run python scripts/measure_headroom.py c-battery --workers 4
    # 2-4c, after C_BATTERY is merged: 7 battery levels x 5 methods (random with 5 reps), stage4 then stage2
    uv run python scripts/measure_headroom.py levels --family stage4 --workers 4
    uv run python scripts/measure_headroom.py levels --family stage2 --workers 4
    # 2-4c: nearest at the low / middle / high level of stages 1-3 (promotion thresholds)
    uv run python scripts/measure_headroom.py stages --workers 4

--sensor-radius 4 re-measures with the smaller sensor without touching the constant (record names get _r4, the
summary files get _r4 before .csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import statistics
import sys
from pathlib import Path

import numpy as np

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.frontier import make_frontier_policy
from drone_rl.rollout import run_episode

EXP = "exp02_baseline-headroom"
LEVELS = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5)  # design section 3
METHODS = ("random", "nearest", "gain", "gainlos", "oracle")  # design section 4
RULES = ("nearest", "gain", "gainlos")  # candidates for the strongest rule (design section 6)
UPPER = "oracle"
RANDOM_REPS = 5  # design section 5
COVERAGE_MARK = 0.95  # t95 (design section 3)
UNLIMITED = 10  # battery B<UNLIMITED x n_reachable> for C_BATTERY (design section 3)
CI_Z = 1.96  # headroom CI: mean +- 1.96 x sd / sqrt(n) (design section 6)
SEEDSET = "pre"


def battery_spec(level: float) -> str:
    return f"L{level:g}"


def suffix(radius: int | None) -> str:
    return "" if radius is None or radius == c.SENSOR_RADIUS else f"_r{radius}"


def write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns))
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})


def merge_csv(path: Path, columns, rows, key) -> None:
    """Replace the rows of `path` whose key matches a new row, keep the others, write in key order."""
    old = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            old = list(csv.DictReader(fh))
    new_keys = {tuple(str(r[k]) for k in key) for r in rows}
    kept = [r for r in old if tuple(r[k] for k in key) not in new_keys]
    write_csv(path, columns, kept + list(rows))


# --- 2-4a: C_BATTERY

def c_battery_row(job: tuple) -> dict:
    """nearest with an unlimited battery on one building: t95, dist_home[t95] and their ratio to floor_cells."""
    k, seed, radius = job
    b = ev._stage_building(k, seed)
    env = ev._make_env(False, radius)
    trace = run_episode(env, make_frontier_policy("nearest", sensor_radius=radius), b, UNLIMITED * b.n_reachable)
    t95 = next((t for t, cov in enumerate(trace.coverage) if cov >= COVERAGE_MARK), None)
    dh = None if t95 is None else int(trace.dist_home[t95])
    ratio = None if t95 is None else (t95 + dh) / b.floor_cells
    return {"seed": b.seed, "n_reachable": b.n_reachable, "floor_cells": b.floor_cells, "t95": t95,
            "dist_home_t95": dh, "ratio": ratio, "success": trace.success}


def start_meta() -> dict:
    """contract.run_meta() taken before a step writes anything; every meta of the step uses it.

    Taken later, the dirty check would also see the step's own output files (tracked once committed) and call
    clean code dirty.
    """
    base = c.run_meta()
    if base["dirty"]:
        print("WARNING: tracked files differ from the commit (dirty); results measured this way are not used",
              file=sys.stderr)
    return base


def write_meta(base: dict, step: str, **extra) -> None:
    """meta.json in exp_dir (the latest step) and a copy meta_<step>.json that the next step does not overwrite."""
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**base, "step": step, **extra}, ensure_ascii=False, indent=2, default=str) + "\n"
    (out / "meta.json").write_text(text)
    (out / f"meta_{step}.json").write_text(text)


def pool_map(fn, jobs, workers: int):
    if workers == 1:
        return [fn(j) for j in jobs]
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(fn, jobs, chunksize=1)


def run_c_battery(family: str, workers: int, radius: int | None) -> dict:
    base = start_meta()
    k = ev.parse_family(family)
    jobs = [(k, s, radius) for s in sorted(c.SEED_SETS[SEEDSET])]
    rows = pool_map(c_battery_row, jobs, workers)
    if not all(r["success"] for r in rows):
        raise RuntimeError("nearest failed to come back: the baseline is broken, the measurement is void")
    out = c.exp_dir(EXP)
    write_csv(out / f"c_battery{suffix(radius)}.csv",
              ("seed", "n_reachable", "floor_cells", "t95", "dist_home_t95", "ratio"), rows)
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    q1, med, q3 = (float(v) for v in np.percentile(ratios, [25, 50, 75])) if ratios else (None,) * 3
    stats = {"n": len(rows), "n_reached": len(ratios), "n_not_reached": len(rows) - len(ratios), "median": med,
             "q1": q1, "q3": q3, "min": min(ratios, default=None), "max": max(ratios, default=None)}
    write_meta(base, f"c-battery{suffix(radius)}", family=family, seedset=SEEDSET, workers=workers,
                     sensor_radius=c.SENSOR_RADIUS if radius is None else radius,
                     battery=f"B{UNLIMITED} x n_reachable", coverage_mark=COVERAGE_MARK, result=stats)
    return stats


# --- 2-4c: battery levels x methods

def batch(method: str, family: str, level: float, workers: int, radius: int | None, base: dict, *,
          reuse: bool = False) -> list[c.EpisodeRecord]:
    """Roll one (method, level) batch and save it. With `reuse`, an existing record of exactly this batch, measured
    clean with the same C_BATTERY, is loaded instead of rolled again (stages share batches with levels)."""
    reps = RANDOM_REPS if method == "random" else 1
    spec = battery_spec(level)
    name = c.record_name(method, None, family, SEEDSET, spec, sensor_radius=radius)
    meta_path = c.eval_records_path(name).parent / "meta.json"
    if reuse and meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("c_battery") == c.C_BATTERY and old.get("dirty") is False and old.get("reps") == reps:
            print(f"reusing {name} (commit {old.get('commit', '?')[:7]})")
            return ev.load_records(name)
    recs = ev.run_batch(method, family, SEEDSET, spec, reps=reps, sensor_radius=radius, workers=workers)
    if not all(r.success for r in recs):
        raise RuntimeError(f"{method} at {spec} failed to come back: the baseline is broken")
    ev.save_batch(recs, method, family, SEEDSET, spec, reps=reps, sensor_radius=radius, meta_base=base,
                  workers=workers, c_battery=c.C_BATTERY)
    return recs


def per_building(records: list[c.EpisodeRecord]) -> dict[int, float]:
    """Effective coverage per building (the mean over reps for random)."""
    acc: dict[int, list[float]] = {}
    for r in records:
        acc.setdefault(r.seed, []).append(r.eff_coverage)
    return {s: sum(v) / len(v) for s, v in acc.items()}


def headroom_row(family: str, level: float, by_method: dict[str, list[c.EpisodeRecord]]) -> dict:
    means = {m: ev.summarize(by_method[m])["eff_coverage_mean"] for m in RULES}
    strongest = max(RULES, key=lambda m: (means[m], -RULES.index(m)))  # equal means: the earlier in RULES
    upper, rule = per_building(by_method[UPPER]), per_building(by_method[strongest])
    if set(upper) != set(rule):
        raise RuntimeError("oracle and rule records cover different buildings")
    diffs = [upper[s] - rule[s] for s in sorted(upper)]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    half = CI_Z * sd / math.sqrt(n)
    return {"family": family, "level": level, "strongest_rule": strongest, "mean_diff": mean,
            "ci_low": mean - half, "ci_high": mean + half, "n": n,
            "_upper_below": sum(1 for d in diffs if d < -ev.TIE_EPS), "_means": means}


def run_levels(family: str, workers: int, radius: int | None, levels, methods) -> list[dict]:
    base = start_meta()
    out = c.exp_dir(EXP)
    level_rows, head_rows = [], []
    for level in levels:
        by_method = {m: batch(m, family, level, workers, radius, base) for m in methods}
        for m in methods:
            level_rows.append({"family": family, "level": level, "method": m, **ev.summarize(by_method[m])})
        if set(RULES) | {UPPER} <= set(methods):
            head_rows.append(headroom_row(family, level, by_method))
    sfx = suffix(radius)
    merge_csv(out / f"levels{sfx}.csv", ("family", "level", "method") + c.SUMMARY_KEYS, level_rows,
              ("family", "level", "method"))
    merge_csv(out / f"headroom{sfx}.csv",
              ("family", "level", "strongest_rule", "mean_diff", "ci_low", "ci_high", "n"), head_rows,
              ("family", "level"))
    write_meta(base, f"levels_{family}{sfx}", family=family, seedset=SEEDSET, workers=workers, levels=list(levels),
                     methods=list(methods), random_reps=RANDOM_REPS,
                     sensor_radius=c.SENSOR_RADIUS if radius is None else radius, c_battery=c.C_BATTERY)
    return head_rows


# --- 2-4c: nearest per curriculum stage

def stage_levels(k: int) -> tuple[float, ...]:
    lo, hi = c.stage(k)["levels"]
    return (lo,) if lo == hi else (lo, (lo + hi) / 2, hi)


def run_stages(workers: int, stages=(1, 2, 3)) -> list[dict]:
    base = start_meta()
    rows = []
    for k in stages:
        for level in stage_levels(k):
            recs = batch("nearest", f"stage{k}", level, workers, None, base, reuse=True)
            rows.append({"stage": k, "level": level, "eff_coverage_mean": ev.summarize(recs)["eff_coverage_mean"],
                         "n": len(recs)})
    out = c.exp_dir(EXP)
    write_csv(out / "stage_nearest.csv", ("stage", "level", "eff_coverage_mean", "n"), rows)
    write_meta(base, "stages", seedset=SEEDSET, workers=workers, stages=list(stages),
                     c_battery=c.C_BATTERY)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("c-battery", "levels", "stages"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=4)
        if name != "stages":
            p.add_argument("--family", default="stage4")
            p.add_argument("--sensor-radius", type=int, default=None)
        if name == "levels":
            p.add_argument("--levels", type=float, nargs="+", default=list(LEVELS))
            p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    args = ap.parse_args(argv)

    if args.step == "c-battery":
        s = run_c_battery(args.family, args.workers, args.sensor_radius)
        print(f"C_BATTERY ({args.family}, {SEEDSET}, n {s['n']}): median {s['median']:.4f}  "
              f"q1 {s['q1']:.4f}  q3 {s['q3']:.4f}  min {s['min']:.4f}  max {s['max']:.4f}  "
              f"not reaching {COVERAGE_MARK:.0%}: {s['n_not_reached']}")
    elif args.step == "levels":
        for h in run_levels(args.family, args.workers, args.sensor_radius, args.levels, args.methods):
            means = "  ".join(f"{m} {v:.4f}" for m, v in h["_means"].items())
            print(f"{h['family']} L{h['level']:g}: {means}  strongest {h['strongest_rule']}  headroom "
                  f"{h['mean_diff']:.4f} [{h['ci_low']:.4f}, {h['ci_high']:.4f}]  oracle below rule on "
                  f"{h['_upper_below']}/{h['n']} buildings")
    else:
        for r in run_stages(args.workers):
            print(f"stage {r['stage']} L{r['level']:g}: nearest eff_coverage {r['eff_coverage_mean']:.4f} (n {r['n']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
