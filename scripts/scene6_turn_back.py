"""Scene 6: "look further or go back?" - where each method turns back when the battery is tight. Owned by drone-dev3.

Rule (video-plan.md): the scene-5 building, and the smallest seed where the policy lost (paired diff < 0).
The turn-back step is the first step after which the return distance never grows again. Writes a side-by-side
GIF per building and a still of each method at its turn-back step.
    uv run python scripts/scene6_turn_back.py --policy ppo:<run>:<pct> --rule gainlos [--battery L0.5] [--fake]
"""
from __future__ import annotations

import argparse

import scene5_side_by_side as s5
import scene_common as sc

from drone_rl import record

SCENE = "scene6_turn_back"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s5.add_args(ap)
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=args.fake)
    pspec, rspec, pol, rule = s5.load(args)
    d = s5.diffs(pol, rule)
    median_seed, med = sc.closest_to_median(d)
    lost = [s for s, v in d.items() if v < -1e-12]
    picks = {"median": median_seed}
    if lost:
        picks["lost"] = sc.smallest_seed(lost)
    chosen = {}
    for name, seed in picks.items():
        traces, frames = s5.pair_frames(pspec, rspec, s5.by_seed(pol)[seed], s5.by_seed(rule)[seed], args.battery,
                                        args.fake, f"  diff {d[seed]:+.3f}")
        sc.write_gif(frames, out / f"{name}_side_by_side.gif", fake=args.fake)
        if not args.no_video:
            s5.videos(traces, pspec, rspec, f"{sc.FAMILY}:{seed}", args, out, f"{name}_")
        steps = {}
        for who, tr in zip(("rule", "policy"), traces):
            t = sc.turn_back_step(tr.dist_home)
            steps[who] = t
            frames_one = record.trace_frames(tr, title=sc.tag(f"{who}  {sc.FAMILY}:{seed}  turn back at step {t}",
                                                               args.fake))
            record.write_still(frames_one[t], out / f"{name}_{who}_turn_back.png")
        chosen[name] = {"building": f"{sc.FAMILY}:{seed}", "diff": d[seed], "turn_back_step": steps}
    sc.write_selection(out, rule="scene-5 building; plus the smallest seed with paired diff < 0. Turn-back step = "
                                 "first step after which dist_home never grows again",
                       chosen={"policy": pspec, "rule": rspec, "battery": args.battery, **chosen},
                       n_match=len(lost), n_total=len(d), n_match_means="buildings the policy lost on", fake=args.fake)
    sc.finish(out, fake=args.fake, scene=SCENE, policy=pspec, rule=rspec, battery=args.battery)


if __name__ == "__main__":
    main()
