"""What the high-level policy picks at each decision: candidate slot (0 = the gainlos choice), or return.

Read-only analysis for the orchestrator's results summary (not a verdict). Wraps macro.HLPolicy so every decision is
logged, rolls the checkpoint on a family / seed set / battery levels, and writes
outputs/analysis/<run>_p<pct>_choices/{decisions.csv, summary.csv, meta.json}.

    uv run python scripts/analyze_hl_choices.py --run hl_curr_16 --pct 100 --family stage2 --seeds val \
        --battery L0.5 L1.0 L1.5
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter

from drone_rl import contract as c
from drone_rl.env import DroneExploreEnv
from drone_rl.evaluate import buildings, parse_battery
from drone_rl.ppo import load_policy
from drone_rl.rollout import run_episode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pct", type=int, default=100)
    ap.add_argument("--family", default="stage2")
    ap.add_argument("--seeds", default="val")
    ap.add_argument("--battery", nargs="+", default=["L0.5", "L1.0", "L1.5"])
    args = ap.parse_args()

    policy = load_policy(c.checkpoint_path(args.run, args.pct))
    log: list[dict] = []
    ctx: dict = {}
    orig_start = policy.macro.start

    def start(a, cand):  # every decision passes through MacroController.start
        st = ctx["state"]
        n = len(cand.cells)
        feasible = [bool(cand.p[i] + cand.h[i] <= st.battery) for i in range(n)]
        log.append(dict(battery=ctx["battery"], seed=ctx["seed"], steps=st.steps, left=st.battery,
                        n_cand=n, n_feasible=sum(feasible), action=int(a),
                        slot0_feasible=int(feasible[0]) if n else -1,
                        chosen_feasible=int(feasible[a]) if a < n else -1))
        return orig_start(a, cand)

    policy.macro.start = start
    orig_call = policy.__call__

    def call(obs, mask, state):
        ctx["state"] = state
        return orig_call(obs, mask, state)

    out = c.OUTPUT_ROOT / "analysis" / f"{args.run}_p{args.pct:03d}_choices"
    out.mkdir(parents=True, exist_ok=True)
    episodes = []
    for spec in args.battery:
        for b in buildings(args.family, args.seeds):
            battery, _ = parse_battery(spec, b)
            ctx.update(battery=spec, seed=b.seed)
            tr = run_episode(DroneExploreEnv(), call, b, battery)
            episodes.append(dict(battery=spec, seed=b.seed, success=tr.success))

    with (out / "decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)

    rows = []
    for spec in args.battery:
        d = [r for r in log if r["battery"] == spec]
        cnt = Counter("return" if r["action"] == c.A_RETURN else ("slot0" if r["action"] == 0 else "other")
                      for r in d)
        eps = [e for e in episodes if e["battery"] == spec]
        rows.append(dict(
            battery=spec, episodes=len(eps), decisions=len(d), decisions_per_episode=round(len(d) / len(eps), 2),
            slot0=round(cnt["slot0"] / len(d), 4), other_slot=round(cnt["other"] / len(d), 4),
            return_=round(cnt["return"] / len(d), 4),
            chose_infeasible=round(sum(r["chosen_feasible"] == 0 for r in d) / len(d), 4),
            slot0_infeasible_share=round(sum(r["slot0_feasible"] == 0 for r in d) / len(d), 4),
            success=round(sum(e["success"] for e in eps) / len(eps), 4)))
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c.write_run_meta(out, run=args.run, pct=args.pct, family=args.family, seeds=args.seeds, battery=args.battery,
                     deterministic=True, analysis="high-level choice shares (not a verdict)")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
