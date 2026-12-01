"""Scene 5: the same building and battery, frontier exploration (strong rule) next to the policy. Owned by drone-dev3.

Rule (video-plan.md): in the hypothesis records at the tight level, the paired difference (policy - strong rule)
per building from evaluate.paired_verdict; the building closest to the median difference, ties -> smaller seed.
Not the building the policy won most on. Writes a side-by-side GIF.
    uv run python scripts/scene5_side_by_side.py --policy ppo:<run>:<pct> --rule gainlos [--battery L0.5] [--fake]
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import record
from drone_rl.evaluate import paired_verdict

SCENE = "scene5_side_by_side"
FAKE_POLICY, FAKE_RULE = "gain", "nearest"  # --fake: gain stands in for the policy


def add_args(ap) -> None:
    sc.add_common_args(ap)
    sc.add_video_arg(ap)
    ap.add_argument("--policy", help="ppo:<run>:<pct> judged in EXP-03")
    ap.add_argument("--rule", help="the strong rule of EXP-02 at the tight level")


def load(args):
    """(policy_spec, rule_spec, policy records, rule records)."""
    if args.fake:
        pol = sc.fake_records(FAKE_POLICY, args.battery, as_method="ppo")
        return f"{sc.FAKE_TAG}:{FAKE_POLICY}", FAKE_RULE, pol, sc.fake_records(FAKE_RULE, args.battery)
    if not (args.policy and args.rule):
        raise SystemExit("--policy and --rule are required (or --fake)")
    return (args.policy, args.rule, sc.records_for(args.policy, args.battery),
            sc.records_for(args.rule, args.battery))


def diffs(pol, rule) -> dict[int, float]:
    return dict(paired_verdict(pol, rule)["diffs"])


def by_seed(records) -> dict:
    return {r.seed: r for r in records if r.rep == 0}


def pair_frames(pspec, rspec, prec, rrec, battery, fake, extra=""):
    traces = [sc.replay_record(rrec), sc.replay_record(prec)]
    title = sc.tag(f"{prec.family}:{prec.seed}  {battery}{extra}", fake)
    return traces, record.side_by_side(traces, [f"rule {rspec}", f"policy {pspec}"], title=title)


def videos(traces, pspec, rspec, building, args, out, prefix) -> None:
    """3D videos of the rule's and the policy's episode (decision 20), same camera for both."""
    for who, spec, tr in zip(("rule", "policy"), (rspec, pspec), traces):
        sc.video(tr, out, f"{prefix}{who}_3d", fake=args.fake, stills="last",
                 title=sc.tag(f"{who} {spec}  {building}  {args.battery}", args.fake),
                 what={"who": who, "policy": spec, "building": building, "battery": args.battery})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=args.fake)
    pspec, rspec, pol, rule = load(args)
    d = diffs(pol, rule)
    seed, med = sc.closest_to_median(d)
    traces, frames = pair_frames(pspec, rspec, by_seed(pol)[seed], by_seed(rule)[seed], args.battery, args.fake,
                                 f"  diff {d[seed]:+.3f} (median {med:+.3f})")
    if not args.no_video:
        videos(traces, pspec, rspec, f"{sc.FAMILY}:{seed}", args, out, "")
    sc.write_gif(frames, out / "side_by_side.gif", fake=args.fake)
    record.write_still(frames[-1], out / "side_by_side_last.png")
    sc.write_selection(out, rule="paired diff (policy - strong rule) closest to the median; ties -> smaller seed",
                       chosen={"policy": pspec, "rule": rspec, "building": f"{sc.FAMILY}:{seed}",
                               "battery": args.battery, "diff": d[seed], "median": med},
                       n_match=sum(1 for v in d.values()
                                   if round(abs(v - med), sc.TIE_DIGITS) == round(abs(d[seed] - med), sc.TIE_DIGITS)),
                       n_total=len(d), n_match_means="buildings equally close to the median", fake=args.fake)
    sc.finish(out, fake=args.fake, scene=SCENE, policy=pspec, rule=rspec, battery=args.battery)


if __name__ == "__main__":
    main()
