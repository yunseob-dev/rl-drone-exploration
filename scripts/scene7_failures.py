"""Scene 7: episodes the policy did not come back from. Owned by drone-dev3.

Rule (video-plan.md): the policy's battery_out episodes in the hypothesis records at the tight level, smallest
seed first, 2 of them (--count 1 when shortened). The failure count is shown as a number. One GIF each.
    uv run python scripts/scene7_failures.py --policy ppo:<run>:<pct> [--battery L0.5] [--count 2] [--fake]
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import contract as c
from drone_rl import record

SCENE = "scene7_failures"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    ap.add_argument("--policy", help="ppo:<run>:<pct> judged in EXP-03")
    ap.add_argument("--count", type=int, default=2)
    args = ap.parse_args(argv)
    if args.fake:
        # rule-based methods always come back, so stand-in failures come from rollout.random_policy (no return rule)
        recs, pspec = sc.fake_failure_records(args.battery), f"{sc.FAKE_TAG}:random_policy"
    elif args.policy:
        recs, pspec = sc.records_for(args.policy, args.battery), args.policy
    else:
        raise SystemExit("--policy is required (or --fake)")
    out = sc.out_dir(SCENE, fake=args.fake)
    recs = [r for r in recs if r.rep == 0]
    fails = sorted((r for r in recs if r.fail_reason == c.FAIL_BATTERY_OUT), key=lambda r: r.seed)
    chosen = []
    for r in fails[: args.count]:
        tr = sc.replay_record(r)
        title = sc.tag(f"{pspec}  {r.family}:{r.seed}  {args.battery}  battery_out {len(fails)}/{len(recs)}",
                       args.fake)
        frames = record.trace_frames(tr, title=title)
        sc.write_gif(frames, out / f"fail_{r.seed}.gif", fake=args.fake)
        record.write_still(frames[-1], out / f"fail_{r.seed}_last.png")
        chosen.append({"building": f"{r.family}:{r.seed}", "steps": r.steps, "coverage": r.coverage,
                       "returning_at_end": r.returning_at_end, "neg_margin_step": r.neg_margin_step})
    sc.write_selection(out, rule=f"policy battery_out episodes, smallest seed first, {args.count}",
                       chosen={"policy": pspec, "battery": args.battery, "episodes": chosen},
                       n_match=len(fails), n_total=len(recs), fake=args.fake)
    sc.finish(out, fake=args.fake, scene=SCENE, policy=pspec, battery=args.battery, count=args.count)


if __name__ == "__main__":
    main()
