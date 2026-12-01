"""Scene 11: the selection policy picks a candidate other than 0 ("a bit further, opens more"). Owned by drone-dev3.

Video material outside the verdict (drone-orch, 2026-12-01). Rule: in the decision table of the selection policy
(outputs/analysis/sel_32_p050_choices/decisions.csv) at --battery, the validation building with the most
decisions that are neither candidate 0 nor return; ties -> smaller seed. That episode is rolled again with the
policy wrapped by DecisionRecorder (a scene-side wrapper; the policy code is not changed), checked against its
evaluation record, and drawn with the chosen goal (gold), candidate 0 = the cell gainlos would pick (purple) and
the other candidates (grey). gainlos on the same building and battery next to it. Validation seeds only.
    uv run python scripts/scene11_select_choice.py [--policy ppo:sel_32:50] [--battery L0.375]
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

import scene_common as sc

from drone_rl import contract as c
from drone_rl.env import DroneExploreEnv
from drone_rl.evaluate import make_policy, parse_policy_spec
from drone_rl.rollout import run_episode
from drone_rl.select import sel_candidates

SCENE = "scene11_select_choice"
FAMILY, SEEDSET = "stage4", "val"


class DecisionRecorder:
    """Wraps a SelectPolicy and writes down, for every primitive call, the decision in effect: the candidates of
    the last decision (rank order), the chosen goal (macro.target; None = return) and its rank. It only reads the
    policy: candidates are recomputed with the same function and the same state the policy uses."""

    needs_truth = False

    def __init__(self, policy):
        self.policy = policy
        self.by_step: dict[int, dict] = {}
        self.current = None
        self.n_decisions = 0
        self.n_other = 0  # decisions for a candidate other than 0

    def __call__(self, obs, mask, state: c.ExploreState) -> int:
        if state.steps == 0:
            self.by_step, self.current, self.n_decisions, self.n_other = {}, None, 0, 0
        decided = state.steps == 0 or self.policy.macro.needs_decision(state)
        cand = sel_candidates(state, self.policy.table) if decided else None
        action = self.policy(obs, mask, state)
        if decided:
            cells = [tuple(int(v) for v in cell) for cell in cand.cells]
            goal = self.policy.macro.target
            rank = cells.index(goal) if goal is not None else None
            self.current = {"goal": goal, "cands": cells, "rank": rank}
            self.n_decisions += 1
            self.n_other += int(rank not in (0, None))
        self.by_step[state.steps] = self.current
        return action

    def choice_steps(self) -> list[int]:
        """Steps where a new decision chose a candidate other than 0."""
        out, prev = [], None
        for t in sorted(self.by_step):
            d = self.by_step[t]
            if d is not prev and d is not None and d["rank"] not in (0, None):
                out.append(t)
            prev = d
        return out

    def per_step(self, steps: int) -> list:
        out, last = [], None
        for t in range(steps + 1):
            last = self.by_step.get(t, last)
            out.append(last)
        return out


def still_steps(choices: list[int], steps: int, parts: int = 3) -> list[int]:
    """The first non-0 choice in each of `parts` equal parts of the episode (parts without one are skipped)."""
    picks = []
    for k in range(parts):
        lo, hi = k * (steps + 1) / parts, (k + 1) * (steps + 1) / parts
        inside = [t for t in choices if lo <= t < hi]
        if inside:
            picks.append(inside[0])
    return picks


def write_choice_stills(out: Path, prefix: str, trace, decisions, picks, frames_per_step: int) -> list[str]:
    """For each picked step: the side-by-side 3D frame, the policy's 3D frame and its top view with the marks."""
    import imageio.v2 as iio2

    from drone_rl import record

    marks, notes = sc.decision_marks(decisions)
    top = record.trace_frames(trace, title="selection policy", marks=marks, notes=notes)
    written = []
    sbs = out / f"{prefix}side_by_side_3d.mp4"
    pol_dirs = sorted(out.glob(f"{prefix}policy_*_3d"))
    pol = pol_dirs[0] / f"{pol_dirs[0].name}.mp4" if pol_dirs else out / "missing.mp4"
    for t in picks:
        i = t * frames_per_step + frames_per_step - 1
        for src, tag in ((sbs, "side_by_side_3d"), (pol, "policy_3d")):
            if src.exists():
                with iio2.get_reader(src) as r:
                    path = out / f"{prefix}choice_step{t:03d}_{tag}.png"
                    iio2.imwrite(path, r.get_data(min(i, r.count_frames() - 1)))
                    written.append(path.name)
        path = out / f"{prefix}choice_step{t:03d}_policy_top.png"
        record.write_still(top[t], path)
        written.append(path.name)
    return written


def choose_seed(table: Path, run: str, pct: int, battery: str) -> tuple[int, int, int, int]:
    """(seed, other decisions, all decisions, buildings) by the scene rule."""
    other, total = collections.Counter(), collections.Counter()
    with open(table, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["run"] == run and int(r["pct"]) == pct and r["battery"] == battery:
                s = int(r["seed"])
                total[s] += 1
                other[s] += int(int(r["action"]) not in (0, c.SEL_A_RETURN))
    if not total:
        raise SystemExit(f"no decisions for {run} {pct}% {battery} in {table}")
    seed = min(total, key=lambda s: (-other[s], s))
    return seed, other[seed], total[seed], len(total)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="ppo:sel_32:50")
    ap.add_argument("--rule", default="gainlos")
    ap.add_argument("--battery", default="L0.375")
    ap.add_argument("--table", default=str(c.OUTPUT_ROOT / "analysis" / "sel_32_p050_choices" / "decisions.csv"))
    ap.add_argument("--frames-per-step", type=int, default=2, help="3D video frames per drone step")
    sc.add_video_arg(ap)
    args = ap.parse_args(argv)
    _, run, pct = parse_policy_spec(args.policy)
    out = sc.out_dir(SCENE, fake=False)
    seed, n_other_table, n_dec_table, n_buildings = choose_seed(Path(args.table), run, pct, args.battery)

    rec = {r.seed: r for r in sc.records_for(args.policy, args.battery, family=FAMILY, seedset=SEEDSET)
           if r.rep == 0}[seed]
    rule = {r.seed: r for r in sc.records_for(args.rule, args.battery, family=FAMILY, seedset=SEEDSET)
            if r.rep == 0}[seed]
    building = sc.parse_building_spec(f"{FAMILY}:{seed}")
    recorder = DecisionRecorder(make_policy(args.policy))
    trace = run_episode(DroneExploreEnv(), recorder, building, rec.battery0)
    got = (trace.actions, trace.success, len(trace.cells) - 1)
    if got != (rec.actions, rec.success, rec.steps) or abs(trace.coverage[-1] - rec.coverage) > 1e-9:
        raise SystemExit("the policy's episode differs from its evaluation record; stop and tell drone-orch")
    steps = len(trace.cells) - 1
    decisions = recorder.per_step(steps)

    lab_rule, lab_pol = f"rule {args.rule}", f"policy {args.policy}"
    traces = sc.pair_scene(out, f"seed{seed}_", {lab_rule: rule, lab_pol: rec},
                           title=f"{FAMILY}:{seed}  {args.battery}", fake=False, with_video=not args.no_video,
                           traces={lab_pol: trace}, decisions={lab_pol: decisions},
                           video_options={"frames_per_step": args.frames_per_step})
    picks = still_steps(recorder.choice_steps(), steps)
    stills = write_choice_stills(out, f"seed{seed}_", trace, decisions, picks, args.frames_per_step)
    sc.write_selection(out, rule=f"{args.table}: {run} {pct}% {args.battery}, the building with the most decisions "
                                 "that are neither candidate 0 nor return; ties -> smaller seed",
                       chosen={"policy": args.policy, "rule": args.rule, "battery": args.battery,
                               "building": f"{FAMILY}:{seed}", "battery0": rec.battery0,
                               "other_decisions_in_table": n_other_table, "decisions_in_table": n_dec_table,
                               "other_decisions_replayed": recorder.n_other, "decisions_replayed": recorder.n_decisions,
                               "policy_result": {"steps": rec.steps, "coverage": rec.coverage,
                                                 "battery_left": rec.battery_left},
                               "rule_result": {"steps": rule.steps, "coverage": rule.coverage,
                                               "battery_left": rule.battery_left}},
                       n_match=1, n_total=n_buildings, n_match_means="the one building chosen by the rule",
                       replayed_steps={k: len(t.cells) - 1 for k, t in traces.items()},
                       choice_stills={"rule": "first non-0 choice in each third of the episode", "steps": picks,
                                      "files": stills},
                       choices={str(t): {"rank": decisions[t]["rank"], "goal": decisions[t]["goal"],
                                         "cand0": decisions[t]["cands"][0]} for t in picks})
    sc.finish(out, fake=False, scene=SCENE, policy=args.policy, rule=args.rule, battery=args.battery,
              table=args.table, family=FAMILY, seedset=SEEDSET, frames_per_step=args.frames_per_step)


if __name__ == "__main__":
    main()
