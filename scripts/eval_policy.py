"""Evaluate one policy on one building family and seed set, save the records and print a summary.

    uv run python scripts/eval_policy.py --policy nearest --family stage4 --seeds val --battery L0.25
    uv run python scripts/eval_policy.py --policy ppo:ppo_curr_32:100 --family stage2 --seeds val --battery L1.0
    uv run python scripts/eval_policy.py --policy random --family stage4 --seeds pre --battery L0.5 --reps 5

Records go to contract.eval_records_path(record_name(...)) unless --name is given (docs/dev/02-contracts.md, 9, 11).
--sensor-radius is for measurements only (EXP-02); it changes the record name (_r<R>).
Never pass --seeds hyp or eval except for the one-time final measurement (docs/dev/00-rules.md, rule 6).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time

from drone_rl import contract as c
from drone_rl import evaluate as ev


def format_summary(label: str, s: dict) -> str:
    def num(v, fmt):
        return "-" if v is None else format(v, fmt)

    return (f"{label}\n"
            f"  episodes {s['n']}  returned {s['n_success']}  return_rate {num(s['return_rate'], '.3f')}"
            f"  (95% CI {num(s['return_ci_low'], '.3f')} - {num(s['return_ci_high'], '.3f')})\n"
            f"  eff_coverage {num(s['eff_coverage_mean'], '.4f')}  coverage {num(s['coverage_mean'], '.4f')}"
            f"  coverage(returned) {num(s['coverage_success_mean'], '.4f')}\n"
            f"  steps median {num(s['steps_median'], '.1f')}  battery_left median(returned)"
            f" {num(s['battery_left_median'], '.1f')}  fail returning/exploring"
            f" {s['fail_returning']}/{s['fail_exploring']}")


DIAG_DIR = "eval_diag/stochastic"  # diagnostic records live outside eval/ so that no verdict ever reads them


def diag_records_path(name: str):
    return c.OUTPUT_ROOT / DIAG_DIR / name / "records.csv"


def run_stochastic(policy_spec: str, family: str, seedset: str, battery: str, *, reps: int = 1,
                   name: str | None = None) -> tuple[str, list[c.EpisodeRecord]]:
    """Diagnostic only: the learned policy sampling its actions (model.predict(..., deterministic=False)).

    Never used for a verdict (the evaluation contract is deterministic). Each episode seeds torch with
    building.seed * 1000 + rep, so a rerun gives the same records. Records go to outputs/eval_diag/stochastic/.
    """
    import torch

    from drone_rl.ppo import load_policy
    from drone_rl.rollout import run_episode

    method, run, pct = ev.parse_policy_spec(policy_spec)
    if method not in ("ppo", "ppo+shield"):
        raise SystemExit("--stochastic is for learned policies (ppo:..., ppo+shield:...) only")
    name = name or c.record_name(method, run, family, seedset, battery, pct=pct)
    shield = {"shield": True} if method == "ppo+shield" else {}
    policy = load_policy(c.checkpoint_path(run, pct), deterministic=False, **shield)
    env = ev._make_env(method == "ppo+shield", None)
    records = []
    for building in ev.buildings(family, seedset):
        level_battery, level = ev.parse_battery(battery, building)
        for rep in range(reps):
            torch.manual_seed(building.seed * 1000 + rep)
            trace = run_episode(env, policy, building, level_battery)
            records.append(ev.to_record(trace, method=method, run=run, pct=pct, family=family, level=level, rep=rep,
                                        sensor_radius=c.SENSOR_RADIUS))
    path = diag_records_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=c.EVAL_RECORD_COLUMNS)
        w.writeheader()
        for r in records:
            w.writerow({k: ("" if v is None else v) for k, v in r.to_row().items()})
    c.write_run_meta(path.parent, policy=policy_spec, family=family, seedset=seedset, battery=battery, reps=reps,
                     name=name, stochastic=True, torch_seed="building.seed * 1000 + rep", diagnostic=True)
    return name, records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="random | nearest | gain | gainlos | oracle | ppo:<run>:<pct> | "
                                                    "ppo+shield:<run>:<pct>")
    ap.add_argument("--family", required=True, help="stage<k>")
    ap.add_argument("--seeds", required=True, choices=sorted(c.SEED_SETS), help="seed set")
    ap.add_argument("--battery", required=True, help="L<level> | B<moves>")
    ap.add_argument("--reps", type=int, default=1, help="episodes per building (random only needs more than 1)")
    ap.add_argument("--sensor-radius", type=int, default=None, help="measurements only")
    ap.add_argument("--name", default=None, help="record name (default: contract.record_name)")
    ap.add_argument("--stochastic", action="store_true",
                    help="diagnostic only: sample the learned policy's actions; records go to outputs/eval_diag/")
    args = ap.parse_args(argv)

    if args.stochastic:
        t0 = time.perf_counter()
        name, records = run_stochastic(args.policy, args.family, args.seeds, args.battery, reps=args.reps,
                                       name=args.name)
        secs = time.perf_counter() - t0
        print(format_summary(name + " (stochastic, diagnostic)", ev.summarize(records)))
        print(f"  saved {diag_records_path(name)}  ({secs:.1f} s)")
        return 0

    t0 = time.perf_counter()
    records = ev.evaluate(args.policy, args.family, args.seeds, args.battery, reps=args.reps, name=args.name,
                          sensor_radius=args.sensor_radius)
    secs = time.perf_counter() - t0
    method, run, pct = ev.parse_policy_spec(args.policy)
    name = args.name or c.record_name(method, run, args.family, args.seeds, args.battery, pct=pct,
                                      sensor_radius=args.sensor_radius)
    print(format_summary(name, ev.summarize(records)))
    print(f"  saved {c.eval_records_path(name)}  ({secs:.1f} s, {secs / max(1, len(records)):.3f} s per episode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
