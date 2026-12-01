"""EXP-05: evaluate sel_16 and summarise it against the fixed reading (design sections 4-5, fixed before measuring).

    uv run python scripts/exp05_sel16.py --evaluate     # run the missing evaluations (ordinary eval records)
    uv run python scripts/exp05_sel16.py                # sel16.csv + meta_sel16.json, and the section-5 reading

Policies (stage2, val seeds, deterministic, L0.125 / L0.25 / L0.375 / L0.5 / L1.0): ppo:sel_16 at 0 / 25 / 50 /
100 %, hl_first_b; gainlos, hl_tight_16 and hl_curr_16 come from the EXP-04 records. Per (policy, level):
return rate, effective coverage, coverage, mean battery left when landing, paired difference against gainlos
(mean, wins / losses / ties). For sel_16 also the 100 % - 0 % paired difference, the 0 % - hl_first_b paired
difference, decisions per episode and the share of decisions that picked slot 0 (an instrumented replay of
the recorded episodes; the replay must give the recorded actions).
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
from drone_rl.ppo import load_policy
from drone_rl.rollout import run_episode

EXP = "exp05_selection-policy-16-trial"
LEVELS = ("L0.125", "L0.25", "L0.375", "L0.5", "L1.0")
TIGHT = ("L0.125", "L0.25", "L0.375")
RUN = "sel_16"
PCTS = (0, 25, 50, 100)
FAMILY, SEEDSET = "stage2", "val"
NEW = tuple(f"ppo:{RUN}:{p}" for p in PCTS) + ("hl_first_b",)
OLD = ("gainlos", "ppo:hl_tight_16:100", "ppo:hl_curr_16:100")
COLS = ("policy", "level", "n", "return_rate", "eff_coverage_mean", "coverage_mean", "battery_left_mean_landed",
        "diff_vs_gainlos_mean", "wins_vs_gainlos", "losses_vs_gainlos", "ties_vs_gainlos", "diff_vs_p000_mean",
        "diff_vs_hl_first_b_mean", "decisions_per_episode", "slot0_share", "record")


def _name(spec: str, battery: str) -> str:
    if spec.startswith("ppo"):
        method, run, pct = spec.split(":")
        return c.record_name(method, run, FAMILY, SEEDSET, battery, pct=int(pct))
    return c.record_name(spec, None, FAMILY, SEEDSET, battery)


def _run(job):
    spec, battery = job
    evaluate(spec, FAMILY, SEEDSET, battery)
    return spec, battery


def run_missing(workers: int) -> None:
    jobs = [(p, b) for p in NEW for b in LEVELS if not c.eval_records_path(_name(p, b)).exists()]
    print(f"{len(jobs)} evaluations to run", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for spec, battery in ex.map(_run, jobs):
            print(f"done {spec} {battery}", flush=True)


def _paired(recs, ref):
    d = np.array([r.eff_coverage - ref[r.seed] for r in recs])
    return d, int((d > 1e-12).sum()), int((d < -1e-12).sum()), int((np.abs(d) <= 1e-12).sum())


def _decisions(pct: int, battery: str, recs) -> tuple[float, float]:
    """Replay the recorded episodes with an instrumented SelectPolicy: decisions per episode, share of slot 0."""
    pol = load_policy(c.checkpoint_path(RUN, pct))
    picks = []
    inner = pol.model.predict

    def predict(obs, **kw):
        a, s = inner(obs, **kw)
        if kw["action_masks"][0]:  # a real choice exists only when there is a candidate
            picks.append(int(a))
        return a, s

    pol.model.predict = predict
    n_dec = []
    for r in recs:
        b = stage_building(2, r.seed)
        before = len(picks)
        tr = run_episode(DroneExploreEnv(), pol, b, r.battery0)
        if tr.actions != r.actions:
            raise RuntimeError(f"replay of {RUN} p{pct} {battery} seed {r.seed} differs from the record")
        n_dec.append(len(picks) - before)
    return float(np.mean(n_dec)), float(np.mean(np.array(picks) == 0)) if picks else float("nan")


def summarise() -> list[dict]:
    rows = []
    for battery in LEVELS:
        ref = {r.seed: r.eff_coverage for r in load_records(_name("gainlos", battery))}
        p0 = {r.seed: r.eff_coverage for r in load_records(_name(f"ppo:{RUN}:0", battery))}
        first = {r.seed: r.eff_coverage for r in load_records(_name("hl_first_b", battery))}
        for spec in NEW + OLD:
            name = _name(spec, battery)
            if not c.eval_records_path(name).exists():
                continue
            recs = load_records(name)
            ok = [r for r in recs if r.success]
            d, w, l, t = _paired(recs, ref)
            row = {"policy": spec, "level": battery, "n": len(recs), "return_rate": round(len(ok) / len(recs), 4),
                   "eff_coverage_mean": round(float(np.mean([r.eff_coverage for r in recs])), 4),
                   "coverage_mean": round(float(np.mean([r.coverage for r in recs])), 4),
                   "battery_left_mean_landed": round(float(np.mean([r.battery_left for r in ok])), 2) if ok else "",
                   "diff_vs_gainlos_mean": round(float(d.mean()), 4), "wins_vs_gainlos": w,
                   "losses_vs_gainlos": l, "ties_vs_gainlos": t, "diff_vs_p000_mean": "",
                   "diff_vs_hl_first_b_mean": "", "decisions_per_episode": "", "slot0_share": "", "record": name}
            if spec.startswith(f"ppo:{RUN}:"):
                pct = int(spec.rsplit(":", 1)[1])
                row["diff_vs_p000_mean"] = round(float(np.mean([r.eff_coverage - p0[r.seed] for r in recs])), 4)
                row["diff_vs_hl_first_b_mean"] = round(
                    float(np.mean([r.eff_coverage - first[r.seed] for r in recs])), 4)
                dec, s0 = _decisions(pct, battery, recs)
                row["decisions_per_episode"], row["slot0_share"] = round(dec, 2), round(s0, 4)
            rows.append(row)
    return rows


def reading(rows) -> dict:
    """Section 5 of the design, applied as fixed."""
    def tight_mean(spec, key="diff_vs_gainlos_mean"):
        return float(np.mean([r[key] for r in rows if r["policy"] == spec and r["level"] in TIGHT]))

    p100, p0 = f"ppo:{RUN}:100", f"ppo:{RUN}:0"
    returns_ok = all(r["return_rate"] == 1.0 for r in rows if r["policy"].startswith(f"ppo:{RUN}:"))
    d100, d0 = tight_mean(p100), tight_mean(p0)
    rl = tight_mean(p100, "diff_vs_p000_mean")
    if not returns_ok:
        row = 0
    elif d100 >= -0.010:
        row = 1
    elif d0 >= -0.010:
        row = 2
    else:
        row = 3
    rl_word = "added" if rl >= 0.010 else ("cut" if rl < -0.010 else "no difference confirmed")
    return {"row": row, "tight_mean_diff_p100": d100, "tight_mean_diff_p000": d0, "rl_share_p100_minus_p000": rl,
            "rl_reading": rl_word, "returns_all_one": returns_ok}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.evaluate:
        run_missing(args.workers)
        return
    rows = summarise()
    read = reading(rows)
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sel16.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    meta = c.run_meta(design="EXP-05 sections 4-5 (fixed before measuring)", run=RUN, pcts=list(PCTS),
                      family=FAMILY, seeds=SEEDSET, levels=list(LEVELS), deterministic=True, reading=read)
    (out / "meta_sel16.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
    for r in rows:
        print(r["level"], f'{r["policy"]:22s}', r["return_rate"], r["eff_coverage_mean"], r["diff_vs_gainlos_mean"],
              f'{r["wins_vs_gainlos"]}/{r["losses_vs_gainlos"]}/{r["ties_vs_gainlos"]}', r["battery_left_mean_landed"],
              r["diff_vs_p000_mean"], r["diff_vs_hl_first_b_mean"], r["decisions_per_episode"], r["slot0_share"])
    print(json.dumps(read, indent=1))


if __name__ == "__main__":
    main()
