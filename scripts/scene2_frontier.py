"""Scene 2: frontier exploration (nearest) with its return rule, top view and battery bar. Owned by drone-dev3.

Rule (video-plan.md): the same building and battery as scene 1, nearest. Writes a GIF and its last frame.
    uv run python scripts/scene2_frontier.py [--battery L0.5] [--fake]
"""
from __future__ import annotations

import argparse

import scene1_intro
import scene_common as sc

from drone_rl import record

SCENE = "scene2_frontier"
POLICY = "nearest"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=args.fake)
    spec = scene1_intro.building_spec(args.fake)
    trace = sc.run_spec(POLICY, spec, args.battery)
    frames = record.trace_frames(trace, title=sc.tag(f"{POLICY} + return rule  {spec}  {args.battery}", args.fake))
    sc.write_gif(frames, out / "nearest.gif", fake=args.fake)
    record.write_still(frames[-1], out / "nearest_last.png")
    sc.write_selection(out, rule="same building and battery as scene 1, nearest",
                       chosen={"policy": POLICY, "building": spec, "battery": args.battery}, n_match=1, n_total=1,
                       fake=args.fake, steps=len(trace.cells) - 1, coverage=trace.coverage[-1], success=trace.success)
    sc.finish(out, fake=args.fake, scene=SCENE, policy=POLICY, building=spec, battery=args.battery)


if __name__ == "__main__":
    main()
