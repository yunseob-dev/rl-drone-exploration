"""EXP-07 gate 1 (design 4.1, fixed before measuring): the 0 % checkpoint of map_32 seed 0 on validation.

    uv run python scripts/exp07_gate1.py --evaluate     # ordinary eval records for ppo:map_32:0, L0.125/0.25/0.375
    uv run python scripts/exp07_gate1.py                # gate1.csv + meta_gate1.json and the row of 4.1

stage4, val seeds (50), deterministic. Per level: return rate, effective coverage, paired difference against the
gainlos record (mean, wins / losses / ties), and the share of real decisions (excluding ties) where the 0 %
checkpoint chose pred_patch's candidate (an instrumented replay of the recorded episodes, which must reproduce
the recorded actions). Row 0: some return rate below 1.00 or agreement below 95 %; row 1: tight mean >= +2.0 %p.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drone_rl import contract as c
from drone_rl.building import stage_building
from drone_rl.env import DroneExploreEnv
from drone_rl.evaluate import evaluate, load_records

EXP = "exp07_map-policy-32"
RUN, PCT = "map_32", 0
FAMILY, SEEDSET = "stage4", "val"
LEVELS = ("L0.125", "L0.25", "L0.375")
COLS = ("policy", "level", "n", "return_rate", "eff_coverage_mean", "diff_vs_gainlos_mean", "wins_vs_gainlos",
        "losses_vs_gainlos", "ties_vs_gainlos", "decisions", "tied_decisions", "agree_pred_patch", "record")


def _name(spec: str, battery: str) -> str:
    if spec.startswith("ppo"):
        method, run, pct = spec.split(":")
        return c.record_name(method, run, FAMILY, SEEDSET, battery, pct=int(pct))
    return c.record_name(spec, None, FAMILY, SEEDSET, battery)


def _eval(battery):
    evaluate(f"ppo:{RUN}:{PCT}", FAMILY, SEEDSET, battery)
    return battery


def _agreement(battery):
    """Replay the recorded episodes; at every real decision compare the model's choice with pred_choice."""
    from drone_rl.mapsel import load_predictor, map_observation, pred_choice, resolve
    from drone_rl.ppo import load_policy
    from drone_rl.rollout import run_episode

    pol = load_policy(c.checkpoint_path(RUN, PCT))
    st0 = json.loads(c.checkpoint_path(RUN, PCT).with_suffix(".json").read_text())
    pred = load_predictor(resolve(st0["predictor"]))
    counts = {"decisions": 0, "tied": 0, "agree": 0}
    inner = pol.model.predict

    def predict(obs, **kw):
        a, s = inner(obs, **kw)
        if kw["action_masks"][0]:
            pc, tied = pred_choice(pred, obs)
            counts["decisions"] += 1
            counts["tied"] += int(tied)
            counts["agree"] += int(not tied and int(a) == pc)
        return a, s

    pol.model.predict = predict
    for r in load_records(_name(f"ppo:{RUN}:{PCT}", battery)):
        tr = run_episode(DroneExploreEnv(), pol, stage_building(4, r.seed), r.battery0)
        if tr.actions != r.actions:
            raise RuntimeError(f"replay of seed {r.seed} {battery} differs from the record")
    return battery, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    if args.evaluate:
        todo = [b for b in LEVELS if not c.eval_records_path(_name(f"ppo:{RUN}:{PCT}", b)).exists()]
        with ProcessPoolExecutor(max(1, len(todo))) as ex:
            for b in ex.map(_eval, todo):
                print("done", b, flush=True)
        return
    with ProcessPoolExecutor(len(LEVELS)) as ex:
        agree = dict(ex.map(_agreement, LEVELS))
    rows = []
    for battery in LEVELS:
        ref = {r.seed: r.eff_coverage for r in load_records(_name("gainlos", battery))}
        for spec in (f"ppo:{RUN}:{PCT}", "hl_first_b", "ppo:sel_32:50", "gainlos"):
            if not c.eval_records_path(_name(spec, battery)).exists():
                continue
            recs = load_records(_name(spec, battery))
            d = np.array([r.eff_coverage - ref[r.seed] for r in recs])
            row = {"policy": spec, "level": battery, "n": len(recs),
                   "return_rate": round(sum(r.success for r in recs) / len(recs), 4),
                   "eff_coverage_mean": round(float(np.mean([r.eff_coverage for r in recs])), 4),
                   "diff_vs_gainlos_mean": round(float(d.mean()), 4), "wins_vs_gainlos": int((d > 1e-12).sum()),
                   "losses_vs_gainlos": int((d < -1e-12).sum()), "ties_vs_gainlos": int((np.abs(d) <= 1e-12).sum()),
                   "decisions": "", "tied_decisions": "", "agree_pred_patch": "", "record": _name(spec, battery)}
            if spec.startswith(f"ppo:{RUN}"):
                k = agree[battery]
                row.update(decisions=k["decisions"], tied_decisions=k["tied"],
                           agree_pred_patch=round(k["agree"] / max(1, k["decisions"] - k["tied"]), 4))
            rows.append(row)
    mine = [r for r in rows if r["policy"] == f"ppo:{RUN}:{PCT}"]
    tight = float(np.mean([r["diff_vs_gainlos_mean"] for r in mine]))
    returns_ok = all(r["return_rate"] == 1.0 for r in mine)
    agree_ok = all(r["agree_pred_patch"] >= 0.95 for r in mine)
    row = 0 if not (returns_ok and agree_ok) else (1 if tight >= 0.020 else 2)
    reading = {"row": row, "tight_mean_diff_vs_gainlos": tight, "returns_all_one": returns_ok,
               "agreement_ok": agree_ok, "agreement": {r["level"]: r["agree_pred_patch"] for r in mine}}
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "gate1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    meta = c.run_meta(design="EXP-07 4.1 (fixed before measuring)", run=RUN, pct=PCT, family=FAMILY,
                      seeds=SEEDSET, levels=list(LEVELS), deterministic=True, reading=reading)
    (out / "meta_gate1.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
    for r in rows:
        print(r["level"], f'{r["policy"]:16s}', r["return_rate"], r["eff_coverage_mean"], r["diff_vs_gainlos_mean"],
              f'{r["wins_vs_gainlos"]}/{r["losses_vs_gainlos"]}/{r["ties_vs_gainlos"]}', r["agree_pred_patch"])
    print(json.dumps(reading, indent=1))


if __name__ == "__main__":
    main()
