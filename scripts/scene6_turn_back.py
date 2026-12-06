"""Scene 6: "look further or go back?" - where each method turns back when the battery is tight. Owned by drone-dev3.

Rule (video-plan.md): the scene-5 building, and the smallest seed where the policy lost (paired diff < 0), at the
scene level (decision 19: L0.25). The turn-back step is the first step after which the return distance never
grows again. Writes a side-by-side top-view GIF per building (the policy's goal and candidate 0 marked when it
has decisions), a still of each method at its turn-back step, and 3D videos for the lost building (the scene-5
building's 3D videos are in scene5_side_by_side).
    uv run python scripts/scene6_turn_back.py [--policy ppo:map_32:0] [--rule gainlos] [--battery L0.25] [--fake]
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
        prec, rrec = s5.by_seed(pol)[seed], s5.by_seed(rule)[seed]
        traces, pdec = s5.pair(out, f"{name}_", pspec, rspec, prec, rrec, args,
                               with_video=(name == "lost" and not args.no_video))
        steps = {}
        for who, (lab, tr) in zip(("rule", "policy"), traces.items()):
            t = sc.turn_back_step(tr.dist_home)
            steps[who] = t
            marks, notes = sc.decision_marks(pdec) if (who == "policy" and pdec) else (None, None)
            frames = record.trace_frames(tr, title=sc.tag(f"{lab}  {sc.FAMILY}:{seed}  turn back at step {t}",
                                                          args.fake), marks=marks, notes=notes)
            record.write_still(frames[t], out / f"{name}_{who}_turn_back.png")
        chosen[name] = {"building": f"{sc.FAMILY}:{seed}", "diff": d[seed], "turn_back_step": steps,
                        "policy_result": {"steps": prec.steps, "coverage": prec.coverage},
                        "rule_result": {"steps": rrec.steps, "coverage": rrec.coverage}}
    sc.write_selection(out, rule="scene-5 building; plus the smallest seed with paired diff < 0. Turn-back step = "
                                 "first step after which dist_home never grows again",
                       chosen={"policy": pspec, "rule": rspec, "battery": args.battery, "median": med, **chosen},
                       n_match=len(lost), n_total=len(d), n_match_means="buildings the policy lost on", fake=args.fake,
                       videos={"median": "see scene5_side_by_side", "lost": "here"})
    sc.finish(out, fake=args.fake, scene=SCENE, policy=pspec, rule=rspec, battery=args.battery,
              frames_per_step=args.frames_per_step)


if __name__ == "__main__":
    main()
