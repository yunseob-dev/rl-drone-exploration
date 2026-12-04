"""Scene 5: the same building and battery, frontier exploration (strong rule) next to the policy. Owned by drone-dev3.

Rule (video-plan.md): in the hypothesis records at the scene level (decision 19: L0.25), the paired difference
(policy - strong rule) per building from evaluate.paired_verdict (equal to EXP-03's diffs_L0250_hyp.csv); the
building closest to the median difference, ties -> smaller seed. Not the building the policy won most on.
A candidate-choosing policy is rolled again with its decisions written down (scene_common.policy_trace) so its
goal cell, candidate 0 (the cell gainlos would pick) and the other candidates are drawn. Writes a side-by-side
top-view GIF, one 3D video per method and a side-by-side 3D video.
    uv run python scripts/scene5_side_by_side.py [--policy ppo:map_32:0] [--rule gainlos] [--battery L0.25] [--fake]
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl.evaluate import paired_verdict

SCENE = "scene5_side_by_side"
FAKE_POLICY, FAKE_RULE = "gain", "nearest"  # --fake: gain stands in for the policy


def add_args(ap) -> None:
    sc.add_common_args(ap)
    sc.add_video_arg(ap)
    ap.add_argument("--policy", default="ppo:map_32:0", help="the policy judged in EXP-03")
    ap.add_argument("--rule", default="gainlos", help="the strong rule at the tight levels (EXP-03)")
    ap.add_argument("--frames-per-step", type=int, default=2, help="3D video frames per drone step")


def load(args):
    """(policy_spec, rule_spec, policy records, rule records)."""
    if args.fake:
        pol = sc.fake_records(FAKE_POLICY, args.battery, as_method="ppo")
        return f"{sc.FAKE_TAG}:{FAKE_POLICY}", FAKE_RULE, pol, sc.fake_records(FAKE_RULE, args.battery)
    return (args.policy, args.rule, sc.records_for(args.policy, args.battery),
            sc.records_for(args.rule, args.battery))


def diffs(pol, rule) -> dict[int, float]:
    return dict(paired_verdict(pol, rule)["diffs"])


def by_seed(records) -> dict:
    return {r.seed: r for r in records if r.rep == 0}


def pair(out, prefix, pspec, rspec, prec, rrec, args, *, with_video: bool) -> dict:
    """pair_scene for one building, with the policy's decisions when it has them. Returns {label: trace}."""
    ptrace, pdec = sc.policy_trace(prec, pspec)
    lab_r, lab_p = f"rule {rspec}", f"policy {pspec}"
    return sc.pair_scene(out, prefix, {lab_r: rrec, lab_p: prec}, title=f"{prec.family}:{prec.seed}  {args.battery}",
                         fake=args.fake, with_video=with_video, traces={lab_p: ptrace},
                         decisions={lab_p: pdec} if pdec else None,
                         video_options={"frames_per_step": args.frames_per_step}), pdec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=args.fake)
    pspec, rspec, pol, rule = load(args)
    d = diffs(pol, rule)
    seed, med = sc.closest_to_median(d)
    prec, rrec = by_seed(pol)[seed], by_seed(rule)[seed]
    traces, pdec = pair(out, f"seed{seed}_", pspec, rspec, prec, rrec, args, with_video=not args.no_video)
    sc.write_selection(out, rule="paired diff (policy - strong rule) closest to the median; ties -> smaller seed",
                       chosen={"policy": pspec, "rule": rspec, "building": f"{sc.FAMILY}:{seed}",
                               "battery": args.battery, "battery0": prec.battery0, "diff": d[seed], "median": med,
                               "policy_result": {"steps": prec.steps, "coverage": prec.coverage},
                               "rule_result": {"steps": rrec.steps, "coverage": rrec.coverage},
                               "decisions_drawn": bool(pdec)},
                       n_match=sum(1 for v in d.values()
                                   if round(abs(v - med), sc.TIE_DIGITS) == round(abs(d[seed] - med), sc.TIE_DIGITS)),
                       n_total=len(d), n_match_means="buildings equally close to the median", fake=args.fake,
                       replayed_steps={k: len(t.cells) - 1 for k, t in traces.items()})
    sc.finish(out, fake=args.fake, scene=SCENE, policy=pspec, rule=rspec, battery=args.battery,
              frames_per_step=args.frames_per_step)


if __name__ == "__main__":
    main()
