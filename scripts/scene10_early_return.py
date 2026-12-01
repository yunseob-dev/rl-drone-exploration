"""Scene 10: a policy that learned to come back returns early, leaving battery, next to gainlos. Owned by drone-dev3.

Video material outside the verdict (drone-orch, 2026-12-01). Rule: stage-2 validation records at --battery;
episodes where the policy landed with --left-min..--left-max battery left and gainlos (same building, same
battery) landed with --rule-left-min..--rule-left-max left; smallest seed first, --count of them. The battery
left is written on screen ("LANDED, n left"). Writes a side-by-side top-view GIF, one 3D video per method and a
side-by-side 3D video. Validation seeds only (not hyp / eval).
    uv run python scripts/scene10_early_return.py [--policy ppo:hl_tight_16:100] [--battery L0.25]
"""
from __future__ import annotations

import argparse

import scene_common as sc

SCENE = "scene10_early_return"
FAMILY, SEEDSET = "stage2", "val"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="ppo:hl_tight_16:100")
    ap.add_argument("--rule", default="gainlos")
    ap.add_argument("--battery", default="L0.25")
    ap.add_argument("--left-min", type=int, default=5)
    ap.add_argument("--left-max", type=int, default=11)
    ap.add_argument("--rule-left-min", type=int, default=1)
    ap.add_argument("--rule-left-max", type=int, default=2)
    ap.add_argument("--count", type=int, default=1)
    sc.add_video_arg(ap)
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=False)
    pol = [r for r in sc.records_for(args.policy, args.battery, family=FAMILY, seedset=SEEDSET) if r.rep == 0]
    rule = {r.seed: r for r in sc.records_for(args.rule, args.battery, family=FAMILY, seedset=SEEDSET)
            if r.rep == 0}
    match = sorted((r for r in pol if r.success and args.left_min <= r.battery_left <= args.left_max
                    and rule[r.seed].success and args.rule_left_min <= rule[r.seed].battery_left <= args.rule_left_max),
                   key=lambda r: r.seed)
    chosen = []
    for r in match[: args.count]:
        g = rule[r.seed]
        traces = sc.pair_scene(out, f"seed{r.seed}_", {f"rule {args.rule}": g, f"policy {args.policy}": r},
                               title=f"{FAMILY}:{r.seed}  {args.battery}", fake=False, with_video=not args.no_video)
        chosen.append({"building": f"{FAMILY}:{r.seed}", "battery0": r.battery0,
                       "policy": {"steps": r.steps, "coverage": r.coverage, "battery_left": r.battery_left},
                       "rule": {"steps": g.steps, "coverage": g.coverage, "battery_left": g.battery_left},
                       "replayed_left": {k: t.battery[-1] for k, t in traces.items()}})
    sc.write_selection(out, rule=f"{FAMILY} {SEEDSET} {args.battery}: policy landed with {args.left_min}-{args.left_max} "
                                 f"left and {args.rule} with {args.rule_left_min}-{args.rule_left_max} left; "
                                 f"smallest seed first, {args.count}",
                       chosen={"policy": args.policy, "rule": args.rule, "battery": args.battery, "episodes": chosen},
                       n_match=len(match), n_total=len(pol), n_match_means="buildings matching the rule")
    sc.finish(out, fake=False, scene=SCENE, policy=args.policy, rule=args.rule, battery=args.battery,
              left=[args.left_min, args.left_max], rule_left=[args.rule_left_min, args.rule_left_max],
              count=args.count, family=FAMILY, seedset=SEEDSET)


if __name__ == "__main__":
    main()
