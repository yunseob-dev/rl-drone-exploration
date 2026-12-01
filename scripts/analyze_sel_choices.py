"""What the selection policy picks (12c): candidate slot (0 = the gainlos choice) at each real decision.

Read-only analysis for the results summary and the video (not a verdict). Wraps select.SelectPolicy so every
decision is logged, rolls each checkpoint on a family / seed set / battery levels (deterministic), and writes
outputs/analysis/<run>_p<pct>_choices/{decisions.csv, summary.csv, meta.json} for the first pct given; the other
pcts are rows of the same files (column pct) for comparison.

    uv run python scripts/analyze_sel_choices.py --run sel_32 --pct 50 0 --family stage4 --seeds val \
        --battery L0.125 L0.25 L0.375 L0.625

A decision is "real" when there is at least one candidate (otherwise only the return is legal). Phase of a decision:
remaining battery / battery0 > 2/3 early, > 1/3 middle, else late. Never pass --seeds hyp or eval.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drone_rl import contract as c
from drone_rl.env import DroneExploreEnv
from drone_rl.evaluate import buildings, parse_battery
from drone_rl.ppo import load_policy
from drone_rl.rollout import run_episode

DEC_COLS = ("run", "pct", "battery", "seed", "battery0", "steps", "battery_left", "left_frac", "phase", "n_cand",
            "action", "p", "h", "los_gain", "ratio", "p0", "h0", "los_gain0", "ratio0")
FEATS = ("p", "h", "los_gain", "ratio")


def _phase(frac: float) -> str:
    return "early" if frac > 2 / 3 else ("middle" if frac > 1 / 3 else "late")


def _roll(job):
    run, pct, family, seedset, spec = job
    pol = load_policy(c.checkpoint_path(run, pct))
    rows, ctx = [], {}
    orig_start = pol.macro.start

    def start(a, cand):  # every decision passes through MacroController.start
        st = ctx["state"]
        n = len(cand.cells)
        if n:  # a real choice
            a = int(a)
            ratio = cand.los_gain / cand.p
            frac = st.battery / st.battery0
            rows.append(dict(run=run, pct=pct, battery=spec, seed=ctx["seed"], battery0=st.battery0, steps=st.steps,
                             battery_left=st.battery, left_frac=round(frac, 4), phase=_phase(frac), n_cand=n,
                             action=a, p=int(cand.p[a]), h=int(cand.h[a]), los_gain=int(cand.los_gain[a]),
                             ratio=round(float(ratio[a]), 4), p0=int(cand.p[0]), h0=int(cand.h[0]),
                             los_gain0=int(cand.los_gain[0]), ratio0=round(float(ratio[0]), 4)))
        return orig_start(a, cand)

    pol.macro.start = start

    def logged(obs, mask, state):
        ctx["state"] = state
        return pol(obs, mask, state)

    n_ep = 0
    for b in buildings(family, seedset):
        battery, _ = parse_battery(spec, b)
        ctx["seed"] = b.seed
        tr = run_episode(DroneExploreEnv(), logged, b, battery)
        if not tr.success:
            raise RuntimeError(f"{run} p{pct} {spec} seed {b.seed}: the ruled return failed")
        n_ep += 1
    return run, pct, spec, n_ep, rows


def _summary(run, pct, spec, n_ep, rows) -> dict:
    a = np.array([r["action"] for r in rows])
    other = [r for r in rows if r["action"] != 0]
    out = {"run": run, "pct": pct, "battery": spec, "episodes": n_ep, "decisions": len(rows),
           "decisions_per_episode": round(len(rows) / n_ep, 2), "slot0_share": round(float((a == 0).mean()), 4),
           "non0_decisions": len(other)}
    ranks = Counter(r["action"] for r in other)
    for label, keys in (("rank1", (1,)), ("rank2", (2,)), ("rank3", (3,)), ("rank4_7", range(4, 8)),
                        ("rank8_15", range(8, 16))):
        out[f"non0_{label}_share"] = round(sum(ranks[k] for k in keys) / len(other), 4) if other else ""
    for f in FEATS:
        d = np.array([r[f] - r[f + "0"] for r in other], dtype=float)
        out[f"non0_{f}_diff_mean"] = round(float(d.mean()), 4) if len(d) else ""
        out[f"non0_{f}_diff_median"] = round(float(np.median(d)), 4) if len(d) else ""
    for ph in ("early", "middle", "late"):
        at = [r for r in rows if r["phase"] == ph]
        out[f"{ph}_decisions"] = len(at)
        out[f"{ph}_non0_share"] = round(sum(r["action"] != 0 for r in at) / len(at), 4) if at else ""
        out[f"non0_in_{ph}_share"] = round(sum(r["phase"] == ph for r in other) / len(other), 4) if other else ""
    return out



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="sel_32")
    ap.add_argument("--pct", type=int, nargs="+", default=[50, 0])
    ap.add_argument("--family", default="stage4")
    ap.add_argument("--seeds", default="val", choices=("val", "pre"))
    ap.add_argument("--battery", nargs="+", default=["L0.125", "L0.25", "L0.375", "L0.625"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = [(args.run, p, args.family, args.seeds, b) for p in args.pct for b in args.battery]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(_roll, jobs))
    out = c.OUTPUT_ROOT / "analysis" / f"{args.run}_p{args.pct[0]:03d}_choices"
    out.mkdir(parents=True, exist_ok=True)
    dec = [r for res in results for r in res[4]]
    with open(out / "decisions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DEC_COLS)
        w.writeheader()
        w.writerows(dec)
    summ = [_summary(*res) for res in results]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    c.write_run_meta(out, run=args.run, pcts=args.pct, family=args.family, seeds=args.seeds, battery=args.battery,
                     deterministic=True, phases="left/battery0: >2/3 early, >1/3 middle, else late")
    keys = ("pct", "battery", "decisions_per_episode", "slot0_share", "non0_rank1_share", "non0_rank2_share",
            "non0_rank3_share", "non0_rank4_7_share", "non0_rank8_15_share", "non0_p_diff_mean", "non0_h_diff_mean",
            "non0_los_gain_diff_mean", "non0_ratio_diff_mean", "early_non0_share", "middle_non0_share",
            "late_non0_share")
    for s in summ:
        print(" ".join(f"{k}={s[k]}" for k in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
