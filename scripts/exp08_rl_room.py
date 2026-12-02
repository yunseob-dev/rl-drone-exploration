"""EXP-08 sections 4 and 5: evaluate the map-policy RL runs on validation and apply the fixed choice rule.

    uv run python scripts/exp08_rl_room.py --evaluate     # roll what is missing (spawn, 4 processes)
    uv run python scripts/exp08_rl_room.py --summary      # rl_room.csv + meta_rl_room.json, the judged policy

Runs map_32_k10, map_32_k10_fast, map_32_k10_open at 25 / 50 / 100 %; stage4, val (50), deterministic, levels
L0.125 / L0.25 / L0.375 / L0.625 / L1.0. gainlos and map_32 0 % val records are reused. Each rolled batch also
writes choices/<record name>.json: the share of decisions taking candidate slot 0, and the share where the map_32
0 % policy, asked at the same state (same candidates, same observation), would have chosen differently.
The policy is loaded only through evaluate.make_policy("ppo:<run>:<pct>"). Never hyp or eval seeds.

Section 5 (fixed): a checkpoint is a candidate when its choice value (mean effective coverage over L0.25 / L0.625 /
L1.0, EXP-03 section 5) is above map_32 0 %'s 0.89519 and its tight three-level mean paired difference to map_32 0 %
is at least +1.0 %p; a return rate below 1.00 at any level excludes it. The candidate with the highest choice value
(ties: higher tight mean) is EXP-03's judged policy; with no candidate it is map_32 0 %.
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

EXP = "exp08_map-policy-rl-room"
FAMILY, SEEDSET = "stage4", "val"
CHOICE = ("L0.25", "L0.625", "L1.0")  # EXP-03 section 5
TIGHT = ("L0.125", "L0.25", "L0.375")
LEVELS = ("L0.125", "L0.25", "L0.375", "L0.625", "L1.0")
RUNS = ("map_32_k10", "map_32_k10_fast", "map_32_k10_open")
PCTS = (25, 50, 100)
BASE = "ppo:map_32:0"  # the reference: map_32's 0 % checkpoint
BASE_CHOICE_VALUE = 0.89519  # section 5.1, fixed before measurement
MIN_TIGHT_VS_BASE = 0.01  # section 5.1: +1.0 %p
COLS = ("policy", "level", "n", "return_rate", "eff_coverage_mean", "diff_vs_gainlos_mean", "wins_vs_gainlos",
        "losses_vs_gainlos", "ties_vs_gainlos", "diff_vs_base_mean", "wins_vs_base", "losses_vs_base", "ties_vs_base",
        "slot0_rate", "changed_vs_base_rate", "decisions", "record")


def name(spec: str, battery: str) -> str:
    method, run, pct = ev.parse_policy_spec(spec)
    return c.record_name(method, run, FAMILY, SEEDSET, battery, pct=pct)


def choices_path(spec: str, battery: str):
    return c.exp_dir(EXP) / "choices" / f"{name(spec, battery)}.json"


def roll_batch(job):
    """One (checkpoint, level) over the seeds: records, and per decision slot 0 / the base policy's choice."""
    spec, battery, seeds = job
    from drone_rl.env import DroneExploreEnv
    from drone_rl.mapsel import map_observation
    from drone_rl.frontier import sel_mask
    from drone_rl.rollout import run_episode

    policy = ev.make_policy(spec)
    base = ev.make_policy(BASE)
    log = {"decisions": 0, "with_cand": 0, "slot0": 0, "changed": 0, "per_episode": []}
    seen = {}
    start = policy.macro.start

    def logged_start(a, cand):
        log["decisions"] += 1
        if len(cand.cells):
            log["with_cand"] += 1
            log["slot0"] += int(a) == 0
            ref, _ = base.model.predict(map_observation(cand, seen["state"], seen["obs"]["vec"]),
                                        action_masks=sel_mask(cand), deterministic=True)
            log["changed"] += int(ref) != int(a)
        return start(a, cand)

    policy.macro.start = logged_start
    inner = policy

    def wrapped(obs, mask, state):
        seen["obs"], seen["state"] = obs, state
        return inner(obs, mask, state)

    env = DroneExploreEnv()
    k = ev.parse_family(FAMILY)
    method, run, pct = ev.parse_policy_spec(spec)
    records = []
    for seed in seeds:
        b = ev._stage_building(k, seed)
        batt, level = ev.parse_battery(battery, b)
        d0 = log["decisions"]
        trace = run_episode(env, wrapped, b, batt)
        log["per_episode"].append(log["decisions"] - d0)
        records.append(ev.to_record(trace, method=method, run=run, pct=pct, family=FAMILY, level=level, rep=0,
                                    sensor_radius=c.SENSOR_RADIUS))
    n = log["with_cand"]
    stats = {"slot0_rate": log["slot0"] / n if n else None, "changed_vs_base_rate": log["changed"] / n if n else None,
             "decisions": log["decisions"], "decisions_with_candidates": n,
             "decisions_per_episode": log["per_episode"], "base": BASE}
    return spec, battery, records, stats


def run_missing(runs, workers: int) -> None:
    meta = c.run_meta()
    if meta["dirty"]:
        print("WARNING: code differs from the commit (dirty); results measured this way are not used", file=sys.stderr)
    seeds = sorted(c.SEED_SETS[SEEDSET])
    jobs = [(f"ppo:{r}:{p}", b, seeds) for r in runs for p in PCTS for b in LEVELS
            if c.checkpoint_path(r, p).exists()
            and not (c.eval_records_path(name(f"ppo:{r}:{p}", b)).exists() and choices_path(f"ppo:{r}:{p}", b).exists())]
    missing = [(r, p) for r in runs for p in PCTS if not c.checkpoint_path(r, p).exists()]
    print(f"{len(jobs)} batches to roll; checkpoints not there yet: {missing}", flush=True)
    if workers == 1:
        results = map(roll_batch, jobs)
    else:
        ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))  # spawn: torch does not survive fork
        results = ex.map(roll_batch, jobs)
    for spec, battery, records, stats in results:
        if c.eval_records_path(name(spec, battery)).exists():  # never rewrite a record; it must match
            old = ev.load_records(name(spec, battery))
            if [r.actions for r in old] != [r.actions for r in records]:
                raise RuntimeError(f"{name(spec, battery)}: rolled actions differ from the existing record")
        else:
            ev.save_batch(records, spec, FAMILY, SEEDSET, battery, meta_base=meta, workers=workers, experiment=EXP)
        path = choices_path(spec, battery)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**stats, "commit": meta["commit"], "dirty": meta["dirty"]}, indent=1) + "\n")
        print(f"done {spec} {battery}: slot0 {stats['slot0_rate']} changed vs base {stats['changed_vs_base_rate']}",
              flush=True)
    if workers != 1:
        ex.shutdown()


def paired(recs, ref: dict) -> tuple[float, int, int, int]:
    d = np.array([r.eff_coverage - ref[r.seed] for r in recs])
    return float(d.mean()), int((d > ev.TIE_EPS).sum()), int((d < -ev.TIE_EPS).sum()), int((np.abs(d) <= ev.TIE_EPS).sum())


def summarise(runs) -> list[dict]:
    rows = []
    for battery in LEVELS:
        gl = {r.seed: r.eff_coverage for r in ev.load_records(name("gainlos", battery))}
        base = {r.seed: r.eff_coverage for r in ev.load_records(name(BASE, battery))}
        for spec in dict.fromkeys([BASE] + [f"ppo:{r}:{p}" for r in runs for p in PCTS]):
            if not c.eval_records_path(name(spec, battery)).exists():
                continue
            recs = ev.load_records(name(spec, battery))
            s = ev.summarize(recs)
            dg, dv = paired(recs, gl), paired(recs, base)
            ch = json.loads(choices_path(spec, battery).read_text()) if choices_path(spec, battery).exists() else {}
            rows.append({"policy": spec, "level": battery, "n": s["n"], "return_rate": s["return_rate"],
                         "eff_coverage_mean": s["eff_coverage_mean"], "diff_vs_gainlos_mean": dg[0],
                         "wins_vs_gainlos": dg[1], "losses_vs_gainlos": dg[2], "ties_vs_gainlos": dg[3],
                         "diff_vs_base_mean": dv[0], "wins_vs_base": dv[1], "losses_vs_base": dv[2],
                         "ties_vs_base": dv[3], "slot0_rate": ch.get("slot0_rate"),
                         "changed_vs_base_rate": ch.get("changed_vs_base_rate"), "decisions": ch.get("decisions"),
                         "record": name(spec, battery)})
    return rows


def _mean(rows, spec, key, levels):
    vals = [r[key] for r in rows if r["policy"] == spec and r["level"] in levels]
    return float(np.mean(vals)) if len(vals) == len(levels) else None


def judge(rows, runs) -> dict:
    """Section 5 applied to every checkpoint measured at all five levels."""
    table, candidates = {}, []
    for spec in dict.fromkeys(f"ppo:{r}:{p}" for r in runs for p in PCTS):
        own = [r for r in rows if r["policy"] == spec]
        if len(own) < len(LEVELS):
            table[spec] = {"measured": False}
            continue
        value = _mean(rows, spec, "eff_coverage_mean", CHOICE)
        tight = _mean(rows, spec, "diff_vs_base_mean", TIGHT)
        returns_ok = all(r["return_rate"] == 1.0 for r in own)
        is_cand = returns_ok and value > BASE_CHOICE_VALUE and tight >= MIN_TIGHT_VS_BASE
        table[spec] = {"measured": True, "choice_value": value, "tight_mean_vs_base": tight,
                       "tight_mean_vs_gainlos": _mean(rows, spec, "diff_vs_gainlos_mean", TIGHT),
                       "returns_all_1": returns_ok, "candidate": is_cand}
        if is_cand:
            candidates.append(spec)
    if candidates:
        judged = max(candidates, key=lambda s: (table[s]["choice_value"], table[s]["tight_mean_vs_base"]))
        reading = "강화학습 단계가 보탰다"
    else:
        judged = BASE
        reading = "강화학습 단계에 여지를 줘도 보탠 것을 확인하지 못했다"
    unmeasured = [s for s, t in table.items() if not t["measured"]]
    return {"judged": judged, "reading": reading, "candidates": candidates, "checkpoints": table,
            "unmeasured": unmeasured, "complete": not unmeasured,
            "base_choice_value_fixed": BASE_CHOICE_VALUE,
            "base_choice_value_measured": _mean(rows, BASE, "eff_coverage_mean", CHOICE),
            "base_tight_mean_vs_gainlos": _mean(rows, BASE, "diff_vs_gainlos_mean", TIGHT)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.evaluate:
        run_missing(args.runs, args.workers)
    if args.summary:
        import measure_headroom as mh  # this script's folder is on sys.path when it runs

        rows = summarise(args.runs)
        result = judge(rows, args.runs)
        out = c.exp_dir(EXP)
        out.mkdir(parents=True, exist_ok=True)
        mh.write_csv(out / "rl_room.csv", COLS, rows)
        meta = c.run_meta(design="EXP-08 sections 4 and 5", runs=list(args.runs), pcts=list(PCTS), family=FAMILY,
                          seeds=SEEDSET, levels=list(LEVELS), deterministic=True, base=BASE, result=result)
        (out / "meta_rl_room.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
        for r in rows:
            print(r["level"], f'{r["policy"]:26s}', r["return_rate"], round(r["eff_coverage_mean"], 4),
                  f'gl {r["diff_vs_gainlos_mean"]:+.4f}', f'base {r["diff_vs_base_mean"]:+.4f} '
                  f'{r["wins_vs_base"]}/{r["losses_vs_base"]}/{r["ties_vs_base"]}', r["slot0_rate"],
                  r["changed_vs_base_rate"])
        print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
