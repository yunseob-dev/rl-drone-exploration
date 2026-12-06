"""EXP-04 check 1: the ceiling inside the high-level action space (oracle_cand<K>), against gainlos and oracle.

Design: docs/research/03.Experiments/EXP-04_candidate-ceiling-and-tight-training/00_실험_설계.md, section 2 (the
reading rule of 2.4 is fixed before measurement). Buildings: `pre` only (200), stage4 and stage2 at L0.125, L0.25,
L0.375. gainlos and oracle are the EXP-02 records already in outputs/eval/; only oracle_cand<K> is rolled here.

    uv run python scripts/measure_ceiling.py --workers 4                         # oracle_cand8
    uv run python scripts/measure_ceiling.py --workers 4 --methods oracle_cand16  # if time allows

Records: eval_records_path(record_name(...)). Summary: exp_dir("exp04_candidate-ceiling-and-tight-training")
/ ceiling.csv (rows merged by family, level, method) and meta_ceiling_<method>.json.
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys

import measure_headroom as mh  # this script's folder is on sys.path when it runs

from drone_rl import contract as c
from drone_rl import evaluate as ev

EXP = "exp04_candidate-ceiling-and-tight-training"
FAMILIES = ("stage4", "stage2")
LEVELS = (0.125, 0.25, 0.375)  # design 2.2
REFS = ("gainlos", "oracle")  # design 2.3
SEEDSET = "pre"
CI_Z = 1.96  # 95% interval of the paired mean difference, normal approximation (as EXP-02's headroom)
COLUMNS = ("family", "level", "method", "n", "return_rate", "eff_coverage_mean") + tuple(
    f"vs_{ref}_{k}" for ref in REFS for k in ("mean_diff", "ci_low", "ci_high", "win", "loss", "tie", "p"))


def paired(recs: list[c.EpisodeRecord], ref: list[c.EpisodeRecord]) -> dict:
    """paired_verdict's counts plus the 95% interval of the mean difference."""
    v = ev.paired_verdict(recs, ref)
    d = [x for _, x in v["diffs"]]
    half = CI_Z * (statistics.stdev(d) if len(d) > 1 else 0.0) / math.sqrt(len(d))
    return {"mean_diff": v["mean_diff"], "ci_low": v["mean_diff"] - half, "ci_high": v["mean_diff"] + half,
            "win": v["n_pos"], "loss": v["n_neg"], "tie": v["n_tie"], "p": v["p"]}


def run(method: str, workers: int) -> list[dict]:
    base = mh.start_meta()
    rows = []
    for family in FAMILIES:
        for level in LEVELS:
            spec = mh.battery_spec(level)
            recs = ev.run_batch(method, family, SEEDSET, spec, workers=workers)
            if not all(r.success for r in recs):
                raise RuntimeError(f"{method} {family} {spec} failed to come back: the rule is broken")
            ev.save_batch(recs, method, family, SEEDSET, spec, meta_base=base, workers=workers,
                          c_battery=c.C_BATTERY, experiment=EXP)
            s = ev.summarize(recs)
            row = {"family": family, "level": level, "method": method, "n": s["n"], "return_rate": s["return_rate"],
                   "eff_coverage_mean": s["eff_coverage_mean"]}
            for ref in REFS:
                ref_recs = ev.load_records(c.record_name(ref, None, family, SEEDSET, spec))
                row.update({f"vs_{ref}_{k}": v for k, v in paired(recs, ref_recs).items()})
            rows.append(row)
            print(f"{family} L{level:g} {method}: eff {row['eff_coverage_mean']:.4f} return {row['return_rate']:.3f}"
                  f" | vs gainlos {row['vs_gainlos_mean_diff']:+.4f} [{row['vs_gainlos_ci_low']:+.4f},"
                  f" {row['vs_gainlos_ci_high']:+.4f}] W/L/T {row['vs_gainlos_win']}/{row['vs_gainlos_loss']}/"
                  f"{row['vs_gainlos_tie']} | vs oracle {row['vs_oracle_mean_diff']:+.4f}"
                  f" [{row['vs_oracle_ci_low']:+.4f}, {row['vs_oracle_ci_high']:+.4f}]", flush=True)
    out = c.exp_dir(EXP)
    mh.merge_csv(out / "ceiling.csv", COLUMNS, rows, ("family", "level", "method"))
    out.mkdir(parents=True, exist_ok=True)
    import json

    text = json.dumps({**base, "step": f"ceiling_{method}", "method": method, "families": FAMILIES,
                       "levels": LEVELS, "seedset": SEEDSET, "workers": workers, "references": REFS,
                       "c_battery": c.C_BATTERY}, ensure_ascii=False, indent=2, default=str) + "\n"
    (out / "meta.json").write_text(text)
    (out / f"meta_ceiling_{method}.json").write_text(text)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["oracle_cand8"], choices=["oracle_cand8", "oracle_cand16"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    for m in args.methods:
        run(m, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
