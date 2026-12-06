"""Scene 8: altitude - the drone going over shelves or under desks. Owned by drone-dev3.

Rule (video-plan.md): among the policy's hypothesis episodes at the tight level, the one whose mean_z is closest
to the median mean_z; ties -> smaller seed. Writes selection.json with the viewer command, the viewer page and a
per-level GIF.
    uv run python scripts/scene8_altitude.py --policy ppo:<run>:<pct> [--battery L0.5] [--fake]
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import record, viewer

SCENE = "scene8_altitude"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    sc.add_video_arg(ap)
    ap.add_argument("--policy", help="ppo:<run>:<pct> judged in EXP-03")
    args = ap.parse_args(argv)
    if args.fake:
        recs, pspec = sc.fake_records("gain", args.battery, as_method="ppo"), f"{sc.FAKE_TAG}:gain"
    elif args.policy:
        recs, pspec = sc.records_for(args.policy, args.battery), args.policy
    else:
        raise SystemExit("--policy is required (or --fake)")
    out = sc.out_dir(SCENE, fake=args.fake)
    recs = {r.seed: r for r in recs if r.rep == 0}
    seed, med = sc.closest_to_median({s: r.mean_z for s, r in recs.items()})
    r = recs[seed]
    tr = sc.replay_record(r)
    spec = f"{r.family}:{seed}"
    title = sc.tag(f"{pspec}  {spec}  {args.battery}  mean z {r.mean_z:.2f} (median {med:.2f})", args.fake)
    sc.write_gif(record.trace_frames(tr, view="layers", title=title), out / "layers.gif", fake=args.fake)
    viewer.write_html(tr, out / "viewer.html", title=title, inline=False)
    if not args.no_video:  # a low camera so heights show (decision 20: scene 8 is a 3D video)
        sc.video(tr, out, "viewer3d", fake=args.fake, elev=0.7, radius=2.2, stills="last", title=title,
                 what={"policy": pspec, "building": spec, "battery": args.battery, "mean_z": r.mean_z})
    command = f"uv run python scripts/viewer.py --policy {args.policy} --building {spec} --battery {args.battery}"
    sc.write_selection(out, rule="policy episode with mean_z closest to the median mean_z; ties -> smaller seed",
                       chosen={"policy": pspec, "building": spec, "battery": args.battery, "mean_z": r.mean_z,
                               "median_mean_z": med},
                       n_match=sum(1 for x in recs.values()
                                   if round(abs(x.mean_z - med), sc.TIE_DIGITS) == round(abs(r.mean_z - med), sc.TIE_DIGITS)),
                       n_total=len(recs), fake=args.fake, viewer_command=None if args.fake else command)
    sc.finish(out, fake=args.fake, scene=SCENE, policy=pspec, battery=args.battery)


if __name__ == "__main__":
    main()
