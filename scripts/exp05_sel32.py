"""EXP-05 section 6 (and EXP-03 section 5): sel_32 checkpoint choice, gate 4, and the tight levels on validation.

    uv run python scripts/exp05_sel32.py --evaluate     # run the missing evaluations (ordinary eval records)
    uv run python scripts/exp05_sel32.py                # sel32.csv + meta_sel32.json, choice and gate 4

stage4, val seeds (50), deterministic. Policies: ppo:<run> at 0 / 25 / 50 / 100 %, hl_first_b, gainlos.
Levels: L0.25 / L0.625 / L1.0 (checkpoint choice and gate 4) and L0.125 / L0.375 (with L0.25, the tight levels).
Checkpoint choice (EXP-03 section 5, fixed): highest mean effective coverage over L0.25 / L0.625 / L1.0, ties to the
larger pct. Gate 4 (STATUS): mean return rate over the same three levels >= 0.80. Never hyp or eval seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drone_rl import contract as c
from drone_rl.evaluate import evaluate, load_records

EXP = "exp05_selection-policy-16-trial"
FAMILY, SEEDSET = "stage4", "val"
CHOICE = ("L0.25", "L0.625", "L1.0")
TIGHT = ("L0.125", "L0.25", "L0.375")
LEVELS = ("L0.125", "L0.25", "L0.375", "L0.625", "L1.0")
PCTS = (0, 25, 50, 100)
COLS = ("policy", "level", "n", "return_rate", "eff_coverage_mean", "coverage_mean", "battery_left_mean_landed",
        "diff_vs_gainlos_mean", "wins_vs_gainlos", "losses_vs_gainlos", "ties_vs_gainlos", "diff_vs_p000_mean",
        "record")


def _name(spec: str, battery: str) -> str:
    if spec.startswith("ppo"):
        method, run, pct = spec.split(":")
        return c.record_name(method, run, FAMILY, SEEDSET, battery, pct=int(pct))
    return c.record_name(spec, None, FAMILY, SEEDSET, battery)


def _policies(run: str):
    return tuple(f"ppo:{run}:{p}" for p in PCTS) + ("hl_first_b", "gainlos")


def _run(job):
    spec, battery = job
    evaluate(spec, FAMILY, SEEDSET, battery)
    return spec, battery


def run_missing(run: str, workers: int) -> None:
    jobs = [(p, b) for p in _policies(run) for b in LEVELS if not c.eval_records_path(_name(p, b)).exists()]
    jobs.sort(key=lambda j: j[0] == "gainlos")  # the slow rule last
    print(f"{len(jobs)} evaluations to run", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for spec, battery in ex.map(_run, jobs):
            print(f"done {spec} {battery}", flush=True)


def summarise(run: str):
    rows = []
    for battery in LEVELS:
        ref = {r.seed: r.eff_coverage for r in load_records(_name("gainlos", battery))}
        p0 = {r.seed: r.eff_coverage for r in load_records(_name(f"ppo:{run}:0", battery))}
        for spec in _policies(run):
            recs = load_records(_name(spec, battery))
            ok = [r for r in recs if r.success]
            d = np.array([r.eff_coverage - ref[r.seed] for r in recs])
            rows.append({
                "policy": spec, "level": battery, "n": len(recs), "return_rate": round(len(ok) / len(recs), 4),
                "eff_coverage_mean": round(float(np.mean([r.eff_coverage for r in recs])), 4),
                "coverage_mean": round(float(np.mean([r.coverage for r in recs])), 4),
                "battery_left_mean_landed": round(float(np.mean([r.battery_left for r in ok])), 2) if ok else "",
                "diff_vs_gainlos_mean": round(float(d.mean()), 4), "wins_vs_gainlos": int((d > 1e-12).sum()),
                "losses_vs_gainlos": int((d < -1e-12).sum()), "ties_vs_gainlos": int((np.abs(d) <= 1e-12).sum()),
                "diff_vs_p000_mean": (round(float(np.mean([r.eff_coverage - p0[r.seed] for r in recs])), 4)
                                      if spec.startswith("ppo") else ""),
                "record": _name(spec, battery),
            })
    return rows


def choose(rows, run: str) -> dict:
    def mean(spec, key, levels):
        return float(np.mean([r[key] for r in rows if r["policy"] == spec and r["level"] in levels]))

    scores = {p: mean(f"ppo:{run}:{p}", "eff_coverage_mean", CHOICE) for p in PCTS}
    best = max(PCTS, key=lambda p: (round(scores[p], 12), p))  # ties to the larger pct
    spec = f"ppo:{run}:{best}"
    gate_return = mean(spec, "return_rate", CHOICE)
    return {"choice_scores": scores, "chosen_pct": best, "gate4_mean_return": gate_return,
            "gate4_pass": gate_return >= 0.80,
            "chosen_tight_mean_diff_vs_gainlos": mean(spec, "diff_vs_gainlos_mean", TIGHT),
            "p100_tight_mean_diff_vs_gainlos": mean(f"ppo:{run}:100", "diff_vs_gainlos_mean", TIGHT),
            "p000_tight_mean_diff_vs_gainlos": mean(f"ppo:{run}:0", "diff_vs_gainlos_mean", TIGHT),
            "hl_first_b_tight_mean_diff_vs_gainlos": mean("hl_first_b", "diff_vs_gainlos_mean", TIGHT)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="sel_32")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.evaluate:
        run_missing(args.run, args.workers)
        return
    rows = summarise(args.run)
    ch = choose(rows, args.run)
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.run.replace("sel_", "sel")
    with open(out / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    meta = c.run_meta(design="EXP-05 section 6, EXP-03 section 5", run=args.run, family=FAMILY, seeds=SEEDSET,
                      levels=list(LEVELS), deterministic=True, choice=ch)
    (out / f"meta_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
    for r in rows:
        print(r["level"], f'{r["policy"]:18s}', r["return_rate"], r["eff_coverage_mean"], r["diff_vs_gainlos_mean"],
              f'{r["wins_vs_gainlos"]}/{r["losses_vs_gainlos"]}/{r["ties_vs_gainlos"]}', r["battery_left_mean_landed"],
              r["diff_vs_p000_mean"])
    print(json.dumps(ch, indent=1))


if __name__ == "__main__":
    main()
