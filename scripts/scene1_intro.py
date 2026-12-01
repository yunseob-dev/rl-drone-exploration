"""Scene 1: problem introduction, a 3D rotation the user records from the viewer. Owned by drone-dev3.

Rule (video-plan.md): stage4, the smallest validation seed, the tight battery level, nearest.
Writes selection.json (with the command that opens the viewer), the viewer page and a top-view still.
    uv run python scripts/scene1_intro.py [--battery L0.5] [--fake]
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import contract as c
from drone_rl import record, viewer

SCENE = "scene1_intro"
POLICY = "nearest"


def building_spec(fake: bool) -> str:
    seed = sc.FAKE_SEEDS[0] if fake else min(c.SEED_SETS[sc.SCENE_SEEDSET])
    return f"{sc.FAMILY}:{seed}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=args.fake)
    spec = building_spec(args.fake)
    trace = sc.run_spec(POLICY, spec, args.battery)
    title = sc.tag(f"{POLICY}  {spec}  {args.battery}", args.fake)
    viewer.write_html(trace, out / "viewer.html", title=title, inline=False)
    record.write_still(record.trace_frames(trace, title=title)[-1], out / "top_last.png")
    command = f"uv run python scripts/viewer.py --policy {POLICY} --building {spec} --battery {args.battery}"
    sc.write_selection(out, rule="stage4, smallest validation seed, tight battery level, nearest",
                       chosen={"policy": POLICY, "building": spec, "battery": args.battery}, n_match=1, n_total=1,
                       fake=args.fake, viewer_command=command, steps=len(trace.cells) - 1,
                       coverage=trace.coverage[-1], success=trace.success)
    sc.finish(out, fake=args.fake, scene=SCENE, policy=POLICY, building=spec, battery=args.battery)


if __name__ == "__main__":
    main()
