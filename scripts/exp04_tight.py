"""EXP-04 check 2: evaluate the tight-battery retraining and summarise it (design section 3, fixed in 1f78717).

    uv run python scripts/exp04_tight.py --evaluate     # run the missing evaluations (eval_policy records)
    uv run python scripts/exp04_tight.py                # write tight.csv + meta_tight.json from the records

Policies: ppo:hl_tight_16:100, ppo:hl_curr_16:100, both with ppo+shield, and gainlos; stage2, val seeds,
deterministic, levels L0.125 / L0.25 / L0.375 / L0.5 / L1.0. Records are the ordinary evaluation records
(contract.record_name); existing ones are reused, not measured again.

tight.csv, one row per (policy, level): n, return_rate, eff_coverage_mean, coverage_mean, paired difference of
eff_coverage against gainlos on the same seeds (mean, wins, losses, ties), mean battery left when landing
(successful episodes), failures returning / exploring, record name. Written to
exp_dir("exp04_candidate-ceiling-and-tight-training"); meta_tight.json (not meta.json, which check 1 of dev2 may
write in the same folder).
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drone_rl import contract as c
from drone_rl.evaluate import evaluate, load_records

EXP = "exp04_candidate-ceiling-and-tight-training"
LEVELS = ("L0.125", "L0.25", "L0.375", "L0.5", "L1.0")
POLICIES = ("ppo:hl_tight_16:100", "ppo+shield:hl_tight_16:100", "ppo:hl_curr_16:100", "ppo+shield:hl_curr_16:100",
            "gainlos")
FAMILY, SEEDSET = "stage2", "val"
COLS = ("policy", "level", "n", "return_rate", "eff_coverage_mean", "coverage_mean", "diff_vs_gainlos_mean",
        "wins_vs_gainlos", "losses_vs_gainlos", "ties_vs_gainlos", "battery_left_mean_landed", "fail_returning",
        "fail_exploring", "record")


def _name(spec: str, battery: str) -> str:
    if spec.startswith("ppo"):
        method, run, pct = spec.split(":")
        return c.record_name(method, run, FAMILY, SEEDSET, battery, pct=int(pct))
    return c.record_name(spec, None, FAMILY, SEEDSET, battery)


def _run(job):
    spec, battery = job
    evaluate(spec, FAMILY, SEEDSET, battery)  # saves under record_name, writes its own meta.json
    return spec, battery


def run_missing(workers: int) -> None:
    jobs = [(p, b) for p in POLICIES for b in LEVELS if not c.eval_records_path(_name(p, b)).exists()]
    print(f"{len(jobs)} evaluations to run", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for spec, battery in ex.map(_run, jobs):
            print(f"done {spec} {battery}", flush=True)


def summarise() -> list[dict]:
    rows = []
    for battery in LEVELS:
        ref = {r.seed: r.eff_coverage for r in load_records(_name("gainlos", battery))}
        for spec in POLICIES:
            name = _name(spec, battery)
            recs = load_records(name)
            ok = [r for r in recs if r.success]
            fails = [r for r in recs if not r.success]
            diffs = np.array([r.eff_coverage - ref[r.seed] for r in recs])
            rows.append({
                "policy": spec, "level": battery, "n": len(recs),
                "return_rate": round(len(ok) / len(recs), 4),
                "eff_coverage_mean": round(float(np.mean([r.eff_coverage for r in recs])), 4),
                "coverage_mean": round(float(np.mean([r.coverage for r in recs])), 4),
                "diff_vs_gainlos_mean": round(float(diffs.mean()), 4),
                "wins_vs_gainlos": int((diffs > 1e-12).sum()), "losses_vs_gainlos": int((diffs < -1e-12).sum()),
                "ties_vs_gainlos": int((np.abs(diffs) <= 1e-12).sum()),
                "battery_left_mean_landed": round(float(np.mean([r.battery_left for r in ok])), 2) if ok else "",
                "fail_returning": sum(1 for r in fails if r.returning_at_end),
                "fail_exploring": sum(1 for r in fails if r.returning_at_end is False),
                "record": name,
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--evaluate", action="store_true", help="run the evaluations whose records are missing")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.evaluate:
        run_missing(args.workers)
        return
    rows = summarise()
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tight.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    meta = c.run_meta(design="EXP-04 section 3 (fixed 1f78717)", family=FAMILY, seeds=SEEDSET, levels=list(LEVELS),
                      policies=list(POLICIES), deterministic=True)
    (out / "meta_tight.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
    for r in rows:
        print(r["level"], f'{r["policy"]:28s}', r["return_rate"], r["eff_coverage_mean"], r["diff_vs_gainlos_mean"],
              f'{r["wins_vs_gainlos"]}/{r["losses_vs_gainlos"]}', r["battery_left_mean_landed"],
              f'{r["fail_returning"]}/{r["fail_exploring"]}')


if __name__ == "__main__":
    main()
