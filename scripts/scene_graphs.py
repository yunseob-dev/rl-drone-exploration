"""Result graphs 1-5 of video-plan.md and the EXP-02 curves, as PNGs in scene_dir("graphs"). Owned by drone-dev3.

The numbers come from evaluate.summarize / evaluate.paired_verdict on the evaluation records; nothing is
recomputed here. Graph 5 replays the records (rollout.replay with expect) to count heights step by step.
    uv run python scripts/scene_graphs.py --policy ppo:<run>:<pct> --rule gainlos --run <run> \\
        [--battery L0.125] [--tight L0.125,L0.25,L0.375] [--levels L0.125,...,L1.0] [--exp02-levels L0.25,...] [--fake]
Graphs whose inputs are not given (--run, --exp02-levels) are skipped and listed in meta.json.
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import plots
from drone_rl.evaluate import paired_verdict

SCENE = "graphs"
RULES = ("random", "nearest", "gain", "gainlos", "oracle")  # the five rule-based methods, EXP-02
LABELS = {"random": "무작위", "nearest": "가까운 경계", "gain": "이득÷거리", "gainlos": "이득÷거리 (가림 계산)",
          "oracle": "상한 참고선 (지도를 아는 탐욕)"}
DPI = 150


def label(spec: str, rule: str) -> str:
    if spec in LABELS:
        return LABELS[spec] + (" = 규칙 (강)" if spec == rule else "")
    return f"정책 {spec}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    ap.add_argument("--policy", help="ppo:<run>:<pct> judged in EXP-03")
    ap.add_argument("--rule", help="the strong rule at the tight level")
    ap.add_argument("--run", help="training run for graph 3")
    ap.add_argument("--levels", default="L0.125,L0.25,L0.375,L0.5,L0.75,L1.0",
                    help="battery levels of graph 1 (EXP-03 section 3, decision 18)")
    ap.add_argument("--tight", default=",".join(sc.TIGHT_LEVELS),
                    help="tight levels; graphs 2 and 4 are drawn for each (decision 18: judged level by level)")
    ap.add_argument("--exp02-levels", help="battery levels measured in EXP-02 (pre seeds)")
    args = ap.parse_args(argv)
    if not args.fake and not (args.policy and args.rule):
        ap.error("--policy and --rule are required (or --fake)")
    out = sc.out_dir(SCENE, fake=args.fake)
    levels = args.levels.split(",")
    skipped, made = [], []

    if args.fake:
        pspec, rule, shield = f"{sc.FAKE_TAG}:gain", "nearest", f"{sc.FAKE_TAG}:gainlos"
        methods = ["random", "nearest", "oracle"]

        def recs(spec, battery, seedset="hyp"):
            if spec == pspec:
                return sc.fake_records("gain", battery, as_method="ppo")
            if spec == shield:
                return sc.fake_records("gainlos", battery, as_method="ppo+shield")
            return sc.fake_records(spec, battery)
    else:
        pspec, rule = args.policy, args.rule
        shield = pspec.replace("ppo:", "ppo+shield:", 1)  # the same model with the return mask, supporting only
        methods = ["random", "nearest"] + ([rule] if rule != "nearest" else []) + ["oracle"]

        def recs(spec, battery, seedset="hyp"):
            return sc.records_for(spec, battery, seedset=seedset)

    def save(fig, name):
        fig.savefig(out / name, dpi=DPI)
        made.append(name)

    # Graph 1: effective coverage by battery level (hypothesis seeds), with return rate.
    by_label = {label(m, rule): [r for lv in levels for r in recs(m, lv)] for m in methods}
    by_label[label(pspec, rule)] = [r for lv in levels for r in recs(pspec, lv)]
    shield_label = f"정책 + 귀환 마스크 {shield} (보조)"
    by_label[shield_label] = [r for lv in levels for r in recs(shield, lv)]
    save(plots.battery_curve(by_label, dashed=[shield_label]), "g1_battery_curve.png")

    # Graphs 2 and 4 at each tight level (each level is judged on its own).
    verdicts = {}
    for lv in args.tight.split(","):
        p_lv, r_lv = recs(pspec, lv), recs(rule, lv)
        verdict = paired_verdict(p_lv, r_lv)
        verdicts[lv] = {k: v for k, v in verdict.items() if k != "diffs"}
        name = sc.level_spec(sc.level_of(lv)).replace(".", "")
        save(plots.paired_bars(verdict), f"g2_paired_bars_{name}.png")
        save(plots.margin_hist({label(pspec, rule): p_lv, label(rule, rule): r_lv}), f"g4_margin_hist_{name}.png")
    pol, rul = recs(pspec, args.battery), recs(rule, args.battery)  # graph 5 at the scene level

    # Graph 3: training curve.
    if args.run:
        save(plots.training_curve(args.run), "g3_training_curve.png")
    else:
        skipped.append("g3_training_curve.png (no --run)")

    # Graph 5: heights, from replayed episodes.
    traces = {label(pspec, rule): [sc.replay_record(r) for r in pol if r.rep == 0],
              label(rule, rule): [sc.replay_record(r) for r in rul if r.rep == 0]}
    save(plots.height_hist(traces), "g5_height_hist.png")

    # EXP-02: the five rule-based methods on the pre-study seeds.
    if args.exp02_levels:
        lv2 = args.exp02_levels.split(",")
        rules = {LABELS[m]: [r for lv in lv2 for r in recs(m, lv, "pre")] for m in RULES}
        save(plots.battery_curve(rules), "exp02_battery_curve.png")
    else:
        skipped.append("exp02_battery_curve.png (no --exp02-levels)")

    sc.write_selection(out, rule="all records of the named sets; no choosing",
                       chosen={"policy": pspec, "rule": rule, "tight": args.tight.split(","), "scene_level": args.battery, "levels": levels,
                               "shield": shield, "run": args.run, "exp02_levels": args.exp02_levels},
                       fake=args.fake, verdicts=verdicts)
    sc.finish(out, fake=args.fake, scene=SCENE, made=made, skipped=skipped)


if __name__ == "__main__":
    main()
