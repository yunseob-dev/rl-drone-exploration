"""EXP-05 stage 0: pick the re-decision rule (A or B) with hl_first, no learning.

Design: docs/research/03.Experiments/EXP-05_selection-policy-16-trial/00_실험_설계.md, section 2 (the choice rule of
2.3 is fixed before measurement): mean effective coverage over the three stage4 levels; B if B >= A + 0.5%p,
else A. Also reported: hl_first - gainlos paired differences per size and level, and decisions per episode.

    uv run python scripts/measure_stage0.py --workers 4

Buildings: `pre` (200), stage4 and stage2, L0.125 / L0.25 / L0.375. gainlos comes from the EXP-02 records.
Records: eval_records_path(record_name(...)). Summary: exp_dir("exp05_selection-policy-16-trial") / stage0.csv,
stage0_choice.json and meta_stage0.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import sys

import measure_headroom as mh  # this script's folder is on sys.path when it runs
from measure_ceiling import paired

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.frontier import make_frontier_policy
from drone_rl.rollout import run_episode

EXP = "exp05_selection-policy-16-trial"
RULES = ("hl_first_a", "hl_first_b")
FAMILIES = ("stage4", "stage2")
LEVELS = (0.125, 0.25, 0.375)  # design 2.2
SEEDSET = "pre"
CHOOSE_FAMILY = "stage4"
B_MARGIN = 0.005  # design 2.3: B only if its stage4 three-level mean is at least 0.5%p above A's
COLUMNS = ("family", "level", "rule", "n", "return_rate", "eff_coverage_mean", "decisions_mean", "steps_median",
           "vs_gainlos_mean_diff", "vs_gainlos_ci_low", "vs_gainlos_ci_high", "vs_gainlos_win", "vs_gainlos_loss",
           "vs_gainlos_tie", "vs_gainlos_p")


def roll_one(job: tuple) -> tuple[c.EpisodeRecord, int]:
    """One building: (record, decisions made in the episode)."""
    rule, family, k, seed, battery_spec = job
    building = ev._stage_building(k, seed)
    battery, level = ev.parse_battery(battery_spec, building)
    policy = make_frontier_policy(rule)
    trace = run_episode(ev._make_env(False, None), policy, building, battery)
    rec = ev.to_record(trace, method=rule, run=rule, pct=None, family=family, level=level, rep=0,
                       sensor_radius=c.SENSOR_RADIUS)
    return rec, policy.decisions


def batch(rule: str, family: str, level: float, workers: int) -> tuple[list[c.EpisodeRecord], list[int]]:
    k = ev.parse_family(family)
    jobs = [(rule, family, k, s, mh.battery_spec(level)) for s in sorted(c.SEED_SETS[SEEDSET])]
    if workers == 1:
        out = [roll_one(j) for j in jobs]
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            out = pool.map(roll_one, jobs, chunksize=1)
    return [r for r, _ in out], [d for _, d in out]


def run(workers: int) -> dict:
    base = mh.start_meta()
    rows, eff = [], {}
    for rule in RULES:
        for family in FAMILIES:
            for level in LEVELS:
                spec = mh.battery_spec(level)
                recs, decisions = batch(rule, family, level, workers)
                if not all(r.success for r in recs):
                    raise RuntimeError(f"{rule} {family} {spec} failed to come back: the rule is broken")
                ev.save_batch(recs, rule, family, SEEDSET, spec, meta_base=base, workers=workers,
                              c_battery=c.C_BATTERY, experiment=EXP, decisions=decisions)
                s = ev.summarize(recs)
                ref = ev.load_records(c.record_name("gainlos", None, family, SEEDSET, spec))
                row = {"family": family, "level": level, "rule": rule, "n": s["n"], "return_rate": s["return_rate"],
                       "eff_coverage_mean": s["eff_coverage_mean"], "decisions_mean": statistics.mean(decisions),
                       "steps_median": s["steps_median"]}
                row.update({f"vs_gainlos_{k}": v for k, v in paired(recs, ref).items()})
                rows.append(row)
                eff[(rule, family, level)] = s["eff_coverage_mean"]
                print(f"{rule} {family} L{level:g}: eff {row['eff_coverage_mean']:.4f} return {row['return_rate']:.3f}"
                      f" decisions {row['decisions_mean']:.1f} | vs gainlos {row['vs_gainlos_mean_diff']:+.4f}"
                      f" [{row['vs_gainlos_ci_low']:+.4f}, {row['vs_gainlos_ci_high']:+.4f}] W/L/T"
                      f" {row['vs_gainlos_win']}/{row['vs_gainlos_loss']}/{row['vs_gainlos_tie']}", flush=True)
    mean = {r: statistics.mean(eff[(r, CHOOSE_FAMILY, lv)] for lv in LEVELS) for r in RULES}
    chosen = "B" if mean["hl_first_b"] >= mean["hl_first_a"] + B_MARGIN else "A"
    choice = {"rule": chosen, "stage4_mean_eff": mean, "difference_b_minus_a": mean["hl_first_b"] - mean["hl_first_a"],
              "margin": B_MARGIN, "criterion": "B if B >= A + 0.5%p over the three stage4 levels, else A (design 2.3)"}
    out = c.exp_dir(EXP)
    mh.merge_csv(out / "stage0.csv", COLUMNS, rows, ("family", "level", "rule"))
    (out / "stage0_choice.json").write_text(json.dumps(choice, ensure_ascii=False, indent=2) + "\n")
    text = json.dumps({**base, "step": "stage0", "rules": RULES, "families": FAMILIES, "levels": LEVELS,
                       "seedset": SEEDSET, "workers": workers, "c_battery": c.C_BATTERY, "choice": choice},
                      ensure_ascii=False, indent=2, default=str) + "\n"
    (out / "meta.json").write_text(text)
    (out / "meta_stage0.json").write_text(text)
    print(f"choice: rule {chosen} (stage4 three-level mean A {mean['hl_first_a']:.4f}, B {mean['hl_first_b']:.4f}, "
          f"B - A {choice['difference_b_minus_a']:+.4f})")
    return choice


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    run(args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
