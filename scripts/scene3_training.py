"""Scene 3: the same building explored by checkpoints 0, 25, 50, 100%. Owned by drone-dev3.

Rule (video-plan.md): the building and battery of scenes 1-2; the chosen run's checkpoints CHECKPOINT_PCTS.
Writes one GIF per checkpoint and a side-by-side GIF.
    uv run python scripts/scene3_training.py --run ppo_curr_32 [--battery L0.5] [--fake]
With --fake the checkpoints are stood in for by random, nearest, gain, gainlos.
"""
from __future__ import annotations

import argparse

import scene1_intro
import scene_common as sc

from drone_rl import contract as c
from drone_rl import record

SCENE = "scene3_training"
FAKE_STANDINS = ("random", "nearest", "gain", "gainlos")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    ap.add_argument("--run", help="the chosen training run (EXP-03 section 5)")
    args = ap.parse_args(argv)
    if not args.fake and not args.run:
        ap.error("--run is required (or --fake)")
    out = sc.out_dir(SCENE, fake=args.fake)
    spec = scene1_intro.building_spec(args.fake)
    specs = list(FAKE_STANDINS) if args.fake else [f"ppo:{args.run}:{p}" for p in c.CHECKPOINT_PCTS]
    labels = [f"{p}%" + (f" ({s})" if args.fake else "") for p, s in zip(c.CHECKPOINT_PCTS, specs)]
    traces = [sc.run_spec(s, spec, args.battery) for s in specs]
    for p, lab, tr in zip(c.CHECKPOINT_PCTS, labels, traces):
        sc.write_gif(record.trace_frames(tr, title=sc.tag(f"ckpt {lab}  {spec}  {args.battery}", args.fake)),
                     out / f"ckpt_p{p:03d}.gif", fake=args.fake)
    sbs = record.side_by_side(traces, labels, title=sc.tag(f"{spec}  {args.battery}", args.fake))
    sc.write_gif(sbs, out / "side_by_side.gif", fake=args.fake)
    record.write_still(sbs[-1], out / "side_by_side_last.png")
    sc.write_selection(out, rule="building and battery of scenes 1-2; checkpoints CHECKPOINT_PCTS of the chosen run",
                       chosen={"policies": specs, "building": spec, "battery": args.battery}, n_match=1, n_total=1,
                       fake=args.fake,
                       results=[{"policy": s, "steps": len(t.cells) - 1, "coverage": t.coverage[-1],
                                 "success": t.success} for s, t in zip(specs, traces)])
    ckpts = None if args.fake else [{"pct": p, "path": str(c.checkpoint_path(args.run, p))} for p in c.CHECKPOINT_PCTS]
    sc.finish(out, fake=args.fake, scene=SCENE, run=args.run, checkpoints=ckpts, building=spec, battery=args.battery)


if __name__ == "__main__":
    main()
