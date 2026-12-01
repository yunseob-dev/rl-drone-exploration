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
    args = ap.parse_args(argv)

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
