"""Scene 3: the learning step — sel_32 at 0% (imitating gainlos only) next to 50% (after reinforcement learning).
Owned by drone-dev3.

Rule (video-plan.md "판정 결과에 맞춘 구성", 2026-12-04): the scene-1/2 building (stage4, smallest validation seed)
at the scene level (L0.25). If the two checkpoints take exactly the same moves there, the smallest validation seed
where their moves differ (from the validation records); the rule and "n of 50 differ" go on screen and into
selection.json. Both episodes are rolled again with their decisions written down (goal cell, candidate 0, other
candidates), checked against their records. The end shows only on the last frame. A footer line gives the map_32
fact of EXP-08 (100% and 0% give the same result in 146 of 150 validation episodes), counted here from the
validation records and checked against that number.
    uv run python scripts/scene3_training.py [--run sel_32] [--pcts 0 50] [--battery L0.25] [--fake]
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import contract as c

SCENE = "scene3_training"
MAP_RUN, MAP_LEVELS, MAP_SAME_DOC, MAP_TOTAL_DOC = "map_32", ("L0.125", "L0.25", "L0.375"), 146, 150
MAP_SOURCE = "docs/research/03.Experiments/EXP-08_map-policy-rl-room/00_실험_설계.md (배경)"


def by_seed(records) -> dict:
    return {r.seed: r for r in records if r.rep == 0}


def map_same_results() -> tuple[int, int]:
    """(episodes where map_32 100% and 0% end with the same effective coverage, episodes) over the validation
    records at the three tight levels."""
    same = total = 0
    for lv in MAP_LEVELS:
        a = by_seed(sc.records_for(f"ppo:{MAP_RUN}:0", lv, seedset="val"))
        b = by_seed(sc.records_for(f"ppo:{MAP_RUN}:100", lv, seedset="val"))
        total += len(a)
        same += sum(abs(a[s].eff_coverage - b[s].eff_coverage) <= 1e-12 for s in a)
    return same, total


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    sc.add_video_arg(ap)
    ap.add_argument("--run", default="sel_32")
    ap.add_argument("--pcts", type=int, nargs=2, default=[0, 50])
    ap.add_argument("--frames-per-step", type=int, default=2, help="3D video frames per drone step")
    args = ap.parse_args(argv)
    if args.fake:
        raise SystemExit("scene 3 needs the run's validation records; there is no --fake mode")
    out = sc.out_dir(SCENE, fake=False)
    a_pct, b_pct = args.pcts
    a_spec, b_spec = f"ppo:{args.run}:{a_pct}", f"ppo:{args.run}:{b_pct}"
    a_recs = by_seed(sc.records_for(a_spec, args.battery, seedset=sc.SCENE_SEEDSET))
    b_recs = by_seed(sc.records_for(b_spec, args.battery, seedset=sc.SCENE_SEEDSET))
    seeds = sorted(set(a_recs) & set(b_recs))
    differ = [s for s in seeds if a_recs[s].actions != b_recs[s].actions]
    first = min(c.SEED_SETS[sc.SCENE_SEEDSET])
    seed = first if first in differ else sc.smallest_seed(differ)
    if seed is None:
        raise SystemExit("the two checkpoints take the same moves on every validation building")
    rule_text = (f"stage4:{first} (scenes 1-2) if the two checkpoints act differently there, else the smallest "
                 f"validation seed where they act differently")

    same, total = map_same_results()
    if (same, total) != (MAP_SAME_DOC, MAP_TOTAL_DOC):
        raise SystemExit(f"map_32 100% vs 0%: {same}/{total} same results here, the document says "
                         f"{MAP_SAME_DOC}/{MAP_TOTAL_DOC}; stop and tell drone-orch")

    lab_a = f"{args.run} {a_pct}% (imitates gainlos)"
    lab_b = f"{args.run} {b_pct}% (after RL)"
    traces, decisions = {}, {}
    for lab, rec, spec in ((lab_a, a_recs[seed], a_spec), (lab_b, b_recs[seed], b_spec)):
        traces[lab], decisions[lab] = sc.policy_trace(rec, spec)
    footer = [f"building rule: {'scene 1-2 building' if seed == first else 'first val seed where they act differently'}"
              f"  ({len(differ)} of {len(seeds)} val buildings differ)",
              f"map_32: after RL (100%) and before RL (0%) end the same in {same} of {total} val episodes"]
    sc.pair_scene(out, f"seed{seed}_", {lab_a: a_recs[seed], lab_b: b_recs[seed]},
                  title=f"stage4:{seed}  {args.battery}", fake=False, with_video=not args.no_video, traces=traces,
                  decisions={k: v for k, v in decisions.items() if v}, footer=footer,
                  video_options={"frames_per_step": args.frames_per_step})
    a, b = a_recs[seed], b_recs[seed]
    sc.write_selection(out, rule=rule_text,
                       rule_ko="장면 1·2의 건물(검증 seed 2,000,000)에서 두 체크포인트의 행동열이 다르면 그 건물, 같으면 "
                               "행동열이 처음 달라지는 검증 seed가 가장 작은 건물",
                       chosen={"run": args.run, "pcts": [a_pct, b_pct], "building": f"stage4:{seed}",
                               "battery": args.battery, "battery0": a.battery0,
                               "result": {f"{a_pct}%": {"steps": a.steps, "coverage": a.coverage},
                                          f"{b_pct}%": {"steps": b.steps, "coverage": b.coverage}},
                               "differing_buildings": differ, "scene12_building_differs": first in differ},
                       n_match=len(differ), n_total=len(seeds),
                       n_match_means="validation buildings where the two checkpoints take different moves",
                       footer=footer,
                       map_32_same={"same": same, "total": total, "levels": list(MAP_LEVELS),
                                    "measure": "same effective coverage, map_32 100% vs 0%, val records",
                                    "source": MAP_SOURCE,
                                    "ko": f"map_32: 강화학습 뒤(100%)와 전(0%)이 검증 {total}판 중 {same}판에서 결과가 같다"})
    sc.finish(out, fake=False, scene=SCENE, run=args.run, pcts=[a_pct, b_pct], building=f"stage4:{seed}",
              battery=args.battery, frames_per_step=args.frames_per_step,
              checkpoints=[{"pct": p, "path": str(c.checkpoint_path(args.run, p))} for p in (a_pct, b_pct)])


if __name__ == "__main__":
    main()
