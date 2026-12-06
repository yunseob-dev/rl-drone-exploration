"""Print the summary of saved evaluation records.

    uv run python scripts/eval_summary.py nearest_stage4_val_L0250 gain_stage4_val_L0250

Each name is a record name (contract.record_name); the file is contract.eval_records_path(name).
"""
from __future__ import annotations

import argparse
import sys

from drone_rl import evaluate as ev

COLUMNS = ("name", "n", "return", "ci", "eff_cov", "cov", "cov_ok", "steps_med", "left_med", "fail_r/e")


def row(name: str, s: dict) -> tuple[str, ...]:
    def num(v, fmt):
        return "-" if v is None else format(v, fmt)

    ci = "-" if s["return_ci_low"] is None else f"{s['return_ci_low']:.3f}-{s['return_ci_high']:.3f}"
    return (name, str(s["n"]), num(s["return_rate"], ".3f"), ci, num(s["eff_coverage_mean"], ".4f"),
            num(s["coverage_mean"], ".4f"), num(s["coverage_success_mean"], ".4f"), num(s["steps_median"], ".1f"),
            num(s["battery_left_median"], ".1f"), f"{s['fail_returning']}/{s['fail_exploring']}")


def table(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="record names")
    args = ap.parse_args(argv)
    rows = [COLUMNS] + [row(name, ev.summarize(ev.load_records(name))) for name in args.names]
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
