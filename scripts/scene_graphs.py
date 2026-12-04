"""Result graphs of video-plan.md (graphs 1-4, optional 5) and the EXP-02 curves, as PNGs in scene_dir("graphs").
Owned by drone-dev3.

Nothing that decides the verdict is recomputed here:
- graph 1 (battery curve) draws evaluate.summarize of the hypothesis records (`outputs/eval/*_stage4_hyp_*`);
- graph 2 (paired differences per building) and the verdict summary draw EXP-03's verdict.json and its
  diffs_<level>_<seedset>.csv as they are (with --fake: evaluate.paired_verdict on stand-in records).

    uv run python scripts/scene_graphs.py [--policy ppo:map_32:0] [--rule gainlos] [--reference ppo:sel_32:50] \\
        [--levels L0.125,...,L1.0] [--tight L0.125,L0.25,L0.375] [--run <run>] [--exp02-levels ...] [--height]
Graphs whose inputs are not given (--run, --exp02-levels, --height) are skipped and listed in meta.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import scene_common as sc

from drone_rl import contract as c
from drone_rl import plots
from drone_rl.evaluate import paired_verdict, parse_policy_spec

SCENE = "graphs"
RULES = ("random", "nearest", "gain", "gainlos", "oracle")  # the five rule-based methods, EXP-02
LABELS = {"random": "무작위", "nearest": "가까운 경계", "gain": "이득÷거리", "gainlos": "이득÷거리 (가림 계산)",
          "oracle": "상한 참고선 (지도를 아는 탐욕)"}
EXP03 = "exp03_rl-vs-frontier"
DPI = 150


def label(spec: str, rule: str, *, policy: str | None = None, reference: str | None = None) -> str:
    if spec in LABELS:
        return LABELS[spec] + (" = 규칙 (강)" if spec == rule else "")
    method, run, pct = parse_policy_spec(spec) if ":" in spec and not spec.startswith(sc.FAKE_TAG) else (spec, None, None)
    name = f"{run} {pct}%" if run else spec
    if spec == policy:
        return f"정책 {name} (판정 대상)"
    if spec == reference:
        return f"참고: {name}"
    return f"정책 {name}"


def level_key(level: str) -> str:
    """'L0.125' -> 'L0125' (the level part of record names and of verdict.json)."""
    return c.record_name("nearest", None, "stage4", "hyp", level).rsplit("_", 1)[-1]


def read_diffs(path: Path) -> list[tuple[int, float]]:
    with open(path, newline="") as fh:
        return [(int(r["seed"]), float(r["diff"])) for r in csv.DictReader(fh)]


def verdict_rounds(verdict_path: Path, tight: list[str]) -> tuple[dict, float]:
    """({level: {"rounds": [...with diffs], "final"}}, min_diff) from EXP-03's verdict.json and diffs csv files."""
    v = json.loads(verdict_path.read_text(encoding="utf-8"))
    out = {}
    for lv in tight:
        entry = v["levels"][level_key(lv)]
        rounds = []
        for r in entry["rounds"]:
            diffs = read_diffs(verdict_path.parent / f"diffs_{level_key(lv)}_{r['seedset']}.csv")
            if len(diffs) != r["n"]:
                raise SystemExit(f"{lv} {r['seedset']}: {len(diffs)} diffs but verdict.json says n = {r['n']}")
            rounds.append({**r, "diffs": diffs})
        out[lv] = {"rounds": rounds, "final": entry["final"], "rule": entry["rule"]}
    return out, float(v["criteria"]["min_diff"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_args(ap)
    ap.add_argument("--policy", default="ppo:map_32:0", help="the policy judged in EXP-03")
    ap.add_argument("--rule", default="gainlos", help="the strong rule (EXP-03's comparison)")
    ap.add_argument("--reference", default="ppo:sel_32:50", help="reference policy on graph 1 ('' for none)")
    ap.add_argument("--verdict", default=str(c.exp_dir(EXP03) / "verdict.json"))
    ap.add_argument("--shield", action="store_true", help="also draw the policy with the return mask (dashed)")
    ap.add_argument("--run", help="training run for graph 3")
    ap.add_argument("--height", action="store_true", help="graph 5 (heights; reduced in video-plan.md)")
    ap.add_argument("--levels", default="L0.125,L0.25,L0.375,L0.5,L0.75,L1.0",
                    help="battery levels of graph 1 (EXP-03 section 3, decision 18)")
    ap.add_argument("--tight", default=",".join(sc.TIGHT_LEVELS),
                    help="tight levels; graphs 2 and 4 are drawn for each (decision 18: judged level by level)")
    ap.add_argument("--exp02-levels", help="battery levels measured in EXP-02 (pre seeds)")
    args = ap.parse_args(argv)
    out = sc.out_dir(SCENE, fake=args.fake)
    levels, tight = args.levels.split(","), args.tight.split(",")
    skipped, made = [], []

    if args.fake:
        pspec, rule, reference, shield = f"{sc.FAKE_TAG}:gain", "nearest", "", f"{sc.FAKE_TAG}:gainlos"
        methods = ["random", "nearest", "oracle"]

        def recs(spec, battery, seedset="hyp"):
            if spec == pspec:
                return sc.fake_records("gain", battery, as_method="ppo")
            if spec == shield:
                return sc.fake_records("gainlos", battery, as_method="ppo+shield")
            return sc.fake_records(spec, battery)
    else:
        pspec, rule, reference = args.policy, args.rule, args.reference
        shield = pspec.replace("ppo:", "ppo+shield:", 1)
        methods = ["random", "nearest"] + ([rule] if rule != "nearest" else [])

        def recs(spec, battery, seedset="hyp"):
            return sc.records_for(spec, battery, seedset=seedset)

    def name_of(spec):
        return label(spec, rule, policy=pspec, reference=reference)

    def save(fig, name):
        fig.savefig(out / name, dpi=DPI)
        made.append(name)

    # Graph 1: effective coverage by battery level (hypothesis seeds), with return rate.
    order = methods + ([reference] if reference else []) + [pspec] + (["oracle"] if not args.fake else [])
    by_label = {name_of(m): [r for lv in levels for r in recs(m, lv)] for m in order}
    dashed = []
    if args.shield or args.fake:
        shield_label = f"정책 + 귀환 마스크 (보조)"
        by_label[shield_label] = [r for lv in levels for r in recs(shield, lv)]
        dashed.append(shield_label)
    save(plots.battery_curve(by_label, dashed=dashed), "g1_battery_curve.png")

    # Graph 2 (per building) and the verdict summary: from verdict.json + diffs, or paired_verdict with --fake.
    if args.fake:
        levels_v, min_diff = {}, 0.03
        for lv in tight:
            pv = paired_verdict(recs(pspec, lv), recs(rule, lv))
            levels_v[lv] = {"rounds": [{**pv, "seedset": "hyp"}], "final": pv["verdict"], "rule": rule}
    else:
        levels_v, min_diff = verdict_rounds(Path(args.verdict), tight)
    for lv, entry in levels_v.items():
        for r in entry["rounds"]:
            shown = {**r, "verdict": entry["final"] if r is entry["rounds"][-1] else r["verdict"]}
            save(plots.paired_bars(shown, min_diff=min_diff, title=f"{lv} · {r['seedset']} {r['n']}개"),
                 f"g2_paired_bars_{level_key(lv)}_{r['seedset']}.png")
    save(plots.verdict_summary(levels_v, min_diff=min_diff,
                               title=f"{name_of(pspec)} − {name_of(rule)}: 빠듯한 배터리 세 수준의 판정"),
         "g2_verdict_summary.png")

    # Graph 4: battery left on landing, at each tight level.
    for lv in tight:
        save(plots.margin_hist({name_of(pspec): recs(pspec, lv), name_of(rule): recs(rule, lv)}),
             f"g4_margin_hist_{level_key(lv)}.png")

    # Graph 3: training curve.
    if args.run:
        save(plots.training_curve(args.run), "g3_training_curve.png")
    else:
        skipped.append("g3_training_curve.png (no --run)")

    # Graph 5: heights, from replayed episodes (reduced in video-plan.md; only with --height).
    if args.height:
        pol, rul = recs(pspec, args.battery), recs(rule, args.battery)
        traces = {name_of(pspec): [sc.replay_record(r) for r in pol if r.rep == 0],
                  name_of(rule): [sc.replay_record(r) for r in rul if r.rep == 0]}
        save(plots.height_hist(traces), "g5_height_hist.png")
    else:
        skipped.append("g5_height_hist.png (no --height; reduced in video-plan.md)")

    # EXP-02: the five rule-based methods on the pre-study seeds.
    if args.exp02_levels:
        lv2 = args.exp02_levels.split(",")
        rules = {LABELS[m]: [r for lv in lv2 for r in recs(m, lv, "pre")] for m in RULES}
        save(plots.battery_curve(rules), "exp02_battery_curve.png")
    else:
        skipped.append("exp02_battery_curve.png (no --exp02-levels)")

    sc.write_selection(out, rule="all records of the named sets; no choosing",
                       chosen={"policy": pspec, "rule": rule, "reference": reference or None,
                               "graph1_methods": order, "levels": levels, "tight": tight,
                               "shield": shield if dashed else None, "run": args.run,
                               "verdict_source": None if args.fake else args.verdict,
                               "exp02_levels": args.exp02_levels},
                       fake=args.fake,
                       verdicts={lv: {"final": e["final"], "rounds": [{k: v for k, v in r.items() if k != "diffs"}
                                                                       for r in e["rounds"]]}
                                 for lv, e in levels_v.items()})
    sc.finish(out, fake=args.fake, scene=SCENE, made=made, skipped=skipped)


if __name__ == "__main__":
    main()
