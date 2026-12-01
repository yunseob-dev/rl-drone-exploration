"""Scene 9: a step-by-step (primitive-action) policy that does not come back, next to gainlos. Owned by drone-dev3.

Video material outside the verdict (drone-orch, 2026-12-01). Rule: the stage-2 validation records of the
step-by-step policy at --battery; its battery_out episodes, smallest seed first, --count of them. gainlos on the
same building and battery (its validation record) is shown next to it. Writes, per episode, a side-by-side
top-view GIF and one 3D video per method. Validation seeds only (not hyp / eval).
    uv run python scripts/scene9_stepwise_failure.py [--policy ppo:ppo_curr_16:100] [--battery L0.5] [--count 2]
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import contract as c

SCENE = "scene9_stepwise_failure"
FAMILY, SEEDSET = "stage2", "val"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="ppo:ppo_curr_16:100")
    ap.add_argument("--rule", default="gainlos")
    ap.add_argument("--battery", default="L0.5")
    ap.add_argument("--count", type=int, default=2)
    sc.add_video_arg(ap)
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=False)
    pol = [r for r in sc.records_for(args.policy, args.battery, family=FAMILY, seedset=SEEDSET) if r.rep == 0]
    rule = {r.seed: r for r in sc.records_for(args.rule, args.battery, family=FAMILY, seedset=SEEDSET)
            if r.rep == 0}
    fails = sorted((r for r in pol if r.fail_reason == c.FAIL_BATTERY_OUT), key=lambda r: r.seed)
    chosen = []
    for r in fails[: args.count]:
        g = rule[r.seed]
        title = f"{FAMILY}:{r.seed}  {args.battery}"
        traces = sc.pair_scene(out, f"seed{r.seed}_", {f"rule {args.rule}": g, f"step-by-step {args.policy}": r},
                               title=title, fake=False, with_video=not args.no_video)
        chosen.append({"building": f"{FAMILY}:{r.seed}", "battery0": r.battery0,
                       "policy": {"steps": r.steps, "coverage": r.coverage, "success": r.success,
                                  "returning_at_end": r.returning_at_end, "home_dist_end": r.home_dist_end},
                       "rule": {"steps": g.steps, "coverage": g.coverage, "success": g.success,
                                "battery_left": g.battery_left},
                       "replayed_steps": {k: len(t.cells) - 1 for k, t in traces.items()}})
    sc.write_selection(out, rule=f"{args.policy} battery_out episodes in {FAMILY} {SEEDSET} {args.battery}, "
                                 f"smallest seed first, {args.count}; {args.rule} on the same building",
                       chosen={"policy": args.policy, "rule": args.rule, "battery": args.battery,
                               "episodes": chosen},
                       n_match=len(fails), n_total=len(pol), n_match_means="battery_out episodes of the policy")
    sc.finish(out, fake=False, scene=SCENE, policy=args.policy, rule=args.rule, battery=args.battery,
              count=args.count, family=FAMILY, seedset=SEEDSET)


if __name__ == "__main__":
    main()
