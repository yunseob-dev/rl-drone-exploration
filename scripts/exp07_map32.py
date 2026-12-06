"""EXP-07 sections 3 and 4.2: evaluate a map-patch run on validation after training, choose the checkpoint.

    uv run python scripts/exp07_map32.py --run map_32 --evaluate          # roll what is missing (4 processes)
    uv run python scripts/exp07_map32.py --run map_32 --summary           # <run>.csv + meta_<run>.json

Gate 1 (section 4.1) is scripts/exp07_gate1.py (dev1).

stage4, val seeds (50), deterministic. The policy is loaded only through evaluate.make_policy("ppo:<run>:<pct>")
(ppo.load_policy), so it works for any learned policy load_policy returns. gainlos, hl_first_b and sel_32 val records
are reused. Besides the ordinary eval records, each rolled batch writes choices/<record name>.json with, per decision,
whether the policy took candidate slot 0 and (for the 0% checkpoint) whether it took pred_patch's choice (the largest
predicted gain / P of the run's own predictor, read from its 0 % checkpoint json or meta.json, EXP-06's seed-0
predictor otherwise; decisions where pred_patch ties at the top are left out). --redo-choices recomputes the 0 %
choices without touching existing records. These come from
wrapping the policy's MacroController.start, so they need a policy with a `.macro` (SelectPolicy, MapSelectPolicy).
Checkpoint choice (EXP-03 section 5): highest mean effective coverage over L0.25 / L0.625 / L1.0, ties to the larger
pct. Never hyp or eval seeds.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drone_rl import contract as c
from drone_rl import evaluate as ev

EXP = "exp07_map-policy-32"
FAMILY, SEEDSET = "stage4", "val"
CHOICE = ("L0.25", "L0.625", "L1.0")  # EXP-03 section 5
TIGHT = ("L0.125", "L0.25", "L0.375")
LEVELS = ("L0.125", "L0.25", "L0.375", "L0.625", "L1.0")
PCTS = (0, 25, 50, 100)
RULES = ("gainlos", "hl_first_b")
PREDICTOR = "outputs/exp/exp06_map-patch-gain-prediction/models/patch.pt"  # seed 0 (12d); the fallback


def predictor_for(run: str) -> str:
    """The gain predictor the run was built with: its 0 % checkpoint json, else its meta.json, else PREDICTOR."""
    for path in (c.checkpoint_path(run, 0).with_suffix(".json"), c.train_log_path(run).parent / "meta.json"):
        if path.exists():
            pred = json.loads(path.read_text()).get("predictor")
            if pred:
                return str(pred)
    return PREDICTOR
COLS = ("policy", "level", "n", "return_rate", "eff_coverage_mean", "coverage_mean", "diff_vs_gainlos_mean",
        "wins_vs_gainlos", "losses_vs_gainlos", "ties_vs_gainlos", "diff_vs_p000_mean", "slot0_rate",
        "pred_patch_agree", "decisions", "record")


def name(spec: str, battery: str) -> str:
    method, run, pct = ev.parse_policy_spec(spec)
    return c.record_name(method, run, FAMILY, SEEDSET, battery, pct=pct)


def choices_path(spec: str, battery: str):
    return c.exp_dir(EXP) / "choices" / f"{name(spec, battery)}.json"


# --- rolling one (policy, level) batch with the decisions recorded

def _pred_choice(model, cand, state, vec):
    """pred_patch's slot: largest predicted gain / P (ties: smaller P, then smaller cell); None on a top tie."""
    from drone_rl.gainpred import predict_gain

    score = predict_gain(model, cand, state, vec) / cand.p
    top = score.max()
    if (score == top).sum() > 1:
        return None
    return int(np.argmax(score))


def roll_batch(job) -> tuple[str, str, list, dict]:
    spec, battery, seeds, predictor_path = job  # predictor_path: None, or the predictor to compare 0 % with
    from drone_rl.env import DroneExploreEnv
    from drone_rl.rollout import run_episode

    policy = ev.make_policy(spec)
    predictor = None
    if predictor_path:
        from pathlib import Path

        from drone_rl.core import repo_root
        from drone_rl.gainpred import load_predictor

        path = Path(predictor_path)
        predictor = load_predictor(path if path.is_absolute() else repo_root() / path)
    log = {"slot0": 0, "with_cand": 0, "agree": 0, "compared": 0, "decisions": 0, "per_episode": []}
    seen = {}
    macro = getattr(policy, "macro", None)
    if macro is not None:
        start = macro.start

        def logged_start(a, cand):
            log["decisions"] += 1
            if len(cand.cells):
                log["with_cand"] += 1
                log["slot0"] += int(a) == 0
                if predictor is not None:
                    pc = _pred_choice(predictor, cand, seen["state"], seen["obs"]["vec"])
                    if pc is not None:
                        log["compared"] += 1
                        log["agree"] += pc == int(a)
            return start(a, cand)

        macro.start = logged_start
        inner = policy

        def policy(obs, mask, state):  # noqa: F811 - wraps the loaded policy to see obs and state at decisions
            seen["obs"], seen["state"] = obs, state
            return inner(obs, mask, state)

    env = DroneExploreEnv(shield=spec.startswith("ppo+shield"))
    records = []
    k = ev.parse_family(FAMILY)
    method, run, pct = ev.parse_policy_spec(spec)
    for seed in seeds:
        b = ev._stage_building(k, seed)
        batt, level = ev.parse_battery(battery, b)
        d0 = log["decisions"]
        trace = run_episode(env, policy, b, batt)
        log["per_episode"].append(log["decisions"] - d0)
        records.append(ev.to_record(trace, method=method, run=run, pct=pct, family=FAMILY, level=level, rep=0,
                                    sensor_radius=c.SENSOR_RADIUS))
    stats = {"slot0_rate": log["slot0"] / log["with_cand"] if log["with_cand"] else None,
             "pred_patch_agree": log["agree"] / log["compared"] if log["compared"] else None,
             "decisions": log["decisions"], "decisions_with_candidates": log["with_cand"],
             "pred_patch_compared": log["compared"], "pred_patch_top_ties_left_out": log["with_cand"] - log["compared"]
             if predictor is not None else None, "decisions_per_episode": log["per_episode"],
             "observed": macro is not None, "predictor": predictor_path}
    return spec, battery, records, stats


def run_missing(run: str, levels, pcts, workers: int, redo_choices: bool = False) -> None:
    """Roll each (checkpoint, level) whose record or choices file is missing (with redo_choices, every 0 % batch
    again for its choices). An existing record is never rewritten: the batch is rolled only for its choices, and
    the rolled actions must equal the record's (deterministic policy), else this stops."""
    base = c.run_meta()
    if base["dirty"]:
        print("WARNING: code differs from the commit (dirty); results measured this way are not used", file=sys.stderr)
    seeds = sorted(c.SEED_SETS[SEEDSET])
    pred = predictor_for(run)
    jobs = []
    for p in pcts:
        for b in levels:
            spec = f"ppo:{run}:{p}"
            have_rec = c.eval_records_path(name(spec, b)).exists()
            have_ch = choices_path(spec, b).exists()
            if not (have_rec and have_ch) or (redo_choices and p == 0):
                jobs.append((spec, b, seeds, pred if p == 0 else None))
    print(f"{len(jobs)} batches to roll (0 % compared with {pred})", flush=True)
    if workers == 1:
        results = map(roll_batch, jobs)
    else:
        ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))  # spawn: torch does not survive fork
        results = ex.map(roll_batch, jobs)
    for spec, battery, records, stats in results:
        if c.eval_records_path(name(spec, battery)).exists():
            old = ev.load_records(name(spec, battery))
            if [r.actions for r in old] != [r.actions for r in records]:
                raise RuntimeError(f"{name(spec, battery)}: rolled actions differ from the existing record")
        else:
            ev.save_batch(records, spec, FAMILY, SEEDSET, battery, meta_base=base, workers=workers, experiment=EXP)
        path = choices_path(spec, battery)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**stats, "commit": base["commit"], "dirty": base["dirty"]}, indent=1) + "\n")
        print(f"done {spec} {battery}: slot0 {stats['slot0_rate']} pred_patch agree {stats['pred_patch_agree']}",
              flush=True)
    if workers != 1:
        ex.shutdown()


# --- summary

def sel32_chosen() -> str | None:
    """sel_32's chosen checkpoint (EXP-05 meta_sel32.json), for the comparison row."""
    p = c.OUTPUT_ROOT / "exp" / "exp05_selection-policy-16-trial" / "meta_sel32.json"
    if not p.exists():
        return None
    return f"ppo:sel_32:{json.loads(p.read_text())['choice']['chosen_pct']}"


def summarise(run: str, levels, pcts) -> list[dict]:
    rows = []
    extra = [s for s in (sel32_chosen(),) if s and s.split(":")[1] != run]
    for battery in levels:
        ref = {r.seed: r.eff_coverage for r in ev.load_records(name("gainlos", battery))}
        p0_path = c.eval_records_path(name(f"ppo:{run}:0", battery))
        p0 = {r.seed: r.eff_coverage for r in ev.load_records(name(f"ppo:{run}:0", battery))} if p0_path.exists() else {}
        for spec in [f"ppo:{run}:{p}" for p in pcts] + list(RULES) + extra:
            if not c.eval_records_path(name(spec, battery)).exists():
                continue
            recs = ev.load_records(name(spec, battery))
            d = np.array([r.eff_coverage - ref[r.seed] for r in recs])
            s = ev.summarize(recs)
            ch = json.loads(choices_path(spec, battery).read_text()) if choices_path(spec, battery).exists() else {}
            rows.append({
                "policy": spec, "level": battery, "n": s["n"], "return_rate": s["return_rate"],
                "eff_coverage_mean": s["eff_coverage_mean"], "coverage_mean": s["coverage_mean"],
                "diff_vs_gainlos_mean": float(d.mean()), "wins_vs_gainlos": int((d > ev.TIE_EPS).sum()),
                "losses_vs_gainlos": int((d < -ev.TIE_EPS).sum()), "ties_vs_gainlos": int((np.abs(d) <= ev.TIE_EPS).sum()),
                "diff_vs_p000_mean": (float(np.mean([r.eff_coverage - p0[r.seed] for r in recs]))
                                      if p0 and spec.startswith(f"ppo:{run}:") else None),
                "slot0_rate": ch.get("slot0_rate"), "pred_patch_agree": ch.get("pred_patch_agree"),
                "decisions": ch.get("decisions"), "record": name(spec, battery)})
    return rows


def _mean(rows, spec, key, levels):
    vals = [r[key] for r in rows if r["policy"] == spec and r["level"] in levels and r[key] is not None]
    return float(np.mean(vals)) if len(vals) == len(levels) else None


def choose(rows, run: str) -> dict:
    scores = {p: _mean(rows, f"ppo:{run}:{p}", "eff_coverage_mean", CHOICE) for p in PCTS}
    best = max((p for p in PCTS if scores[p] is not None), key=lambda p: (round(scores[p], 12), p))
    spec = f"ppo:{run}:{best}"
    chosen_minus_p0 = _mean(rows, spec, "diff_vs_p000_mean", TIGHT)
    reading = ("0% chosen: the RL stage added nothing" if best == 0 else
               "the RL stage added" if chosen_minus_p0 is not None and chosen_minus_p0 >= 0.01 else
               "no difference confirmed" if chosen_minus_p0 is not None and chosen_minus_p0 > -0.01 else
               "chosen is below 0% by 1%p or more")
    return {"choice_scores": scores, "chosen_pct": best,
            "chosen_return_rates": {r["level"]: r["return_rate"] for r in rows if r["policy"] == spec},
            "chosen_tight_mean_diff_vs_gainlos": _mean(rows, spec, "diff_vs_gainlos_mean", TIGHT),
            "p000_tight_mean_diff_vs_gainlos": _mean(rows, f"ppo:{run}:0", "diff_vs_gainlos_mean", TIGHT),
            "p100_tight_mean_diff_vs_gainlos": _mean(rows, f"ppo:{run}:100", "diff_vs_gainlos_mean", TIGHT),
            "chosen_minus_p000_tight_mean": chosen_minus_p0, "section_4_2_reading": reading,
            "hl_first_b_tight_mean_diff_vs_gainlos": _mean(rows, "hl_first_b", "diff_vs_gainlos_mean", TIGHT)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--redo-choices", action="store_true",
                    help="roll the 0 %% batches again for their choices only (records are kept, actions checked)")
    args = ap.parse_args(argv)
    levels, pcts = LEVELS, PCTS
    if args.evaluate:
        run_missing(args.run, levels, pcts, args.workers, redo_choices=args.redo_choices)
    if args.summary:
        rows = summarise(args.run, levels, pcts)
        result = {"choice": choose(rows, args.run)}
        out = c.exp_dir(EXP)
        out.mkdir(parents=True, exist_ok=True)
        tag = args.run
        import measure_headroom as mh  # this script's folder is on sys.path when it runs

        mh.write_csv(out / f"{tag}.csv", COLS, rows)
        meta = c.run_meta(design="EXP-07 sections 3 and 4.2", run=args.run, family=FAMILY, seeds=SEEDSET,
                          levels=list(levels), pcts=list(pcts), deterministic=True, predictor=predictor_for(args.run),
                          result=result)
        (out / f"meta_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
        for r in rows:
            print(r["level"], f'{r["policy"]:22s}', r["return_rate"], round(r["eff_coverage_mean"], 4),
                  f'{r["diff_vs_gainlos_mean"]:+.4f}', f'{r["wins_vs_gainlos"]}/{r["losses_vs_gainlos"]}/'
                  f'{r["ties_vs_gainlos"]}', r["slot0_rate"], r["pred_patch_agree"])
        print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
