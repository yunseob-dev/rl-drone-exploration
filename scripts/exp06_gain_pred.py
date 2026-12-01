"""EXP-06 diagnosis: can the known map patch around a candidate predict its real gain? (no reinforcement learning)

Design (fixed before measurement): docs/research/03.Experiments/EXP-06_map-patch-gain-prediction/00_실험_설계.md.

    uv run python scripts/exp06_gain_pred.py collect --workers 4     # hl_first_b on training seeds -> data (untracked)
    uv run python scripts/exp06_gain_pred.py train                    # est / feat / patch -> predict.csv, models/
    uv run python scripts/exp06_gain_pred.py rollout --workers 4      # pred_feat, pred_patch on pre 200 -> rollout.csv

Data: one row per (sampled decision, candidate): the 13 selection features + the 8 vector entries, the known-map
patch around the candidate (13 x 13 across all levels; codes K_UNKNOWN / K_FREE / K_BLOCKED, outside = blocked) and
the real gain (free cells newly revealed from there, the oracle's count). Decisions are sampled with probability
SAMPLE_P per decision (the full set would be several GB); the data file is outputs/exp/<EXP>/data.npz, tracked in
git, and `collect` rebuilds it (same seeds, same samples). Buildings: training seeds only; never hyp, eval or val.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import measure_headroom as mh  # this script's folder is on sys.path when it runs
from measure_ceiling import paired

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.frontier import HLFirst, OracleCandPolicy, candidates, sel_features
from drone_rl.rollout import run_episode

EXP = "exp06_map-patch-gain-prediction"
DATA = c.exp_dir(EXP) / "data.npz"  # tracked in git (13 MB compressed, decision 16)
STAGE = 4
N_EPISODES = 500  # design 3.1: 500 episodes or more
LEVEL_RANGE = (0.125, 0.75)  # design 3.1: battery level uniform over this range
SAMPLE_P = 0.15  # each decision is kept with this probability (size; written to meta)
DATA_SEED = 6  # draws the training-seed buildings, their levels and the decision samples
R = 6  # patch half width: 13 x 13 (design 3.1)
VAL_FRACTION = 0.2  # design 3.1: buildings split 80 / 20
LEVELS = (0.125, 0.25, 0.375)  # design 3.3
REFS = ("gainlos", "oracle_cand16", "hl_first_b")
TRAIN = {"feat": {"epochs": 30, "hidden": 128}, "patch": {"epochs": 15, "hidden": 128, "channels": 32},
         "batch": 512, "lr": 1e-3, "loss": "smooth_l1 on gain / 100", "seed": 0, "torch_threads": 4}


def patch_at(known: np.ndarray, cell) -> np.ndarray:
    pk = np.pad(known, ((0, 0), (R, R), (R, R)), constant_values=c.K_BLOCKED)
    _, y, x = (int(v) for v in cell)
    return pk[:, y:y + 2 * R + 1, x:x + 2 * R + 1]


def cand_inputs(state, obs, cand):
    n = len(cand.cells)
    feats = sel_features(cand, state).reshape(c.SEL_K, c.SEL_FEATS)[:n]
    vec = np.repeat(np.asarray(obs["vec"], dtype=np.float32)[None], n, axis=0)
    patches = np.stack([patch_at(state.known, cell) for cell in cand.cells]).astype(np.uint8)
    return np.concatenate([feats, vec], axis=1).astype(np.float32), patches


# --- 1. collect

class Collector(HLFirst):
    def __init__(self, oracle: OracleCandPolicy, rng):
        super().__init__("B")
        self.oracle, self.rng, self.rows = oracle, rng, []

    def __call__(self, obs, mask, state):
        deciding = state.steps == 0 or self.needs_decision(state)
        if deciding and self.rng.random() < SAMPLE_P:
            cand = candidates(state, k=c.SEL_K, table=self.table, shield=True)
            if len(cand.cells):
                x, patches = cand_inputs(state, obs, cand)
                gain = self.oracle.gains(state.known, cand.cells)
                self.rows.append((x, patches, gain, cand.p.copy(), cand.los_gain.copy()))
        return super().__call__(obs, mask, state)


def collect_one(job):
    idx, seed, level = job
    from drone_rl.building import stage_building
    from drone_rl.env import DroneExploreEnv

    b = stage_building(STAGE, seed)
    oracle = OracleCandPolicy(c.SEL_K)
    oracle.begin(b)
    pol = Collector(oracle, np.random.default_rng([DATA_SEED, seed]))
    run_episode(DroneExploreEnv(), pol, b, c.battery_for(b, level))
    return idx, pol.rows


def run_collect(workers: int) -> dict:
    rng = np.random.default_rng(DATA_SEED)
    seeds = rng.integers(*c.TRAIN_SEED_RANGE, size=N_EPISODES)
    levels = rng.uniform(*LEVEL_RANGE, size=N_EPISODES)
    jobs = [(i, int(s), float(lv)) for i, (s, lv) in enumerate(zip(seeds, levels))]
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(collect_one, jobs, chunksize=4)
    X, P, G, PP, LG, B, D = [], [], [], [], [], [], []
    dec = 0
    for idx, rows in sorted(out):
        for x, patches, gain, p, lg in rows:
            X.append(x), P.append(patches), G.append(gain), PP.append(p), LG.append(lg)
            B.append(np.full(len(gain), idx)), D.append(np.full(len(gain), dec))
            dec += 1
    data = {"x": np.concatenate(X), "patch": np.concatenate(P), "gain": np.concatenate(G).astype(np.int32),
            "p": np.concatenate(PP).astype(np.int32), "los_gain": np.concatenate(LG).astype(np.int32),
            "building": np.concatenate(B).astype(np.int32), "decision": np.concatenate(D).astype(np.int32),
            "seed": seeds.astype(np.int64), "level": levels}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA, **data)
    summary = {"episodes": N_EPISODES, "decisions": dec, "rows": int(len(data["gain"])),
               "patch_shape": list(data["patch"].shape[1:]), "bytes_uncompressed": int(sum(a.nbytes for a in data.values())),
               "file_bytes": DATA.stat().st_size, "seconds": round(time.perf_counter() - t0, 1),
               "gain_mean": float(data["gain"].mean()), "gain_zero_share": float((data["gain"] == 0).mean())}
    print(json.dumps(summary, indent=2))
    return summary


# --- 2. predictors

def build_models(torch, in_feats: int, levels: int):
    nn = torch.nn
    hid = TRAIN["feat"]["hidden"]

    class Feat(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_feats, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                     nn.Linear(hid, 1))

        def forward(self, x, patch=None):
            return self.net(x).squeeze(-1)

    ch, hp = TRAIN["patch"]["channels"], TRAIN["patch"]["hidden"]

    class Patch(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(3 * levels, ch, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(),
                                      nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(ch * 16 + in_feats, hp), nn.ReLU(), nn.Linear(hp, hp), nn.ReLU(),
                                      nn.Linear(hp, 1))

        def forward(self, x, patch):
            return self.head(torch.cat([self.conv(patch), x], dim=1)).squeeze(-1)

    return Feat, Patch


def one_hot(torch, patch_u8):
    """(N, D, 13, 13) codes -> (N, 3 * D, 13, 13) float: channel 3 * z + code (0 unknown, 1 free, 2 blocked)."""
    t = torch.as_tensor(patch_u8, dtype=torch.long)
    oh = torch.nn.functional.one_hot(t, 3).permute(0, 1, 4, 2, 3)  # N, D, 3, H, W
    return oh.reshape(t.shape[0], -1, t.shape[2], t.shape[3]).float()


def metrics(pred, gain, p, decision) -> dict:
    err = pred - gain
    ss = ((gain - gain.mean()) ** 2).sum()
    hits = tot = 0
    for d in np.unique(decision):
        m = decision == d
        true_ratio, pred_ratio = gain[m] / p[m], pred[m] / p[m]
        pick = int(np.argmax(pred_ratio))
        hits += bool(true_ratio[pick] >= true_ratio.max() - 1e-12)
        tot += 1
    return {"mae": float(np.abs(err).mean()), "r2": float(1 - (err ** 2).sum() / ss), "hit_rate": hits / tot,
            "decisions": tot, "rows": int(len(gain))}


def run_train() -> list[dict]:
    import torch

    torch.manual_seed(TRAIN["seed"])
    torch.set_num_threads(TRAIN["torch_threads"])
    data = np.load(DATA)
    x, patch, gain = data["x"], data["patch"], data["gain"].astype(np.float32)
    p, b, dec, lg = data["p"].astype(np.float32), data["building"], data["decision"], data["los_gain"].astype(np.float32)
    n_build = int(b.max()) + 1
    val_b = np.random.default_rng(DATA_SEED).permutation(n_build)[: int(round(VAL_FRACTION * n_build))]
    val = np.isin(b, val_b)
    tr = ~val
    Feat, Patch = build_models(torch, x.shape[1], patch.shape[1])
    rows = [{"predictor": "est", **metrics(lg[val], gain[val], p[val], dec[val])}]
    models = {}
    xt, yt = torch.as_tensor(x), torch.as_tensor(gain / 100.0)
    for name, cls in (("feat", Feat), ("patch", Patch)):
        model = cls()
        opt = torch.optim.Adam(model.parameters(), lr=TRAIN["lr"])
        idx_tr = np.flatnonzero(tr)
        t0 = time.perf_counter()
        for epoch in range(TRAIN[name]["epochs"]):
            model.train()
            perm = np.random.default_rng([TRAIN["seed"], epoch]).permutation(idx_tr)
            for i in range(0, len(perm), TRAIN["batch"]):
                j = perm[i:i + TRAIN["batch"]]
                pt = one_hot(torch, patch[j]) if name == "patch" else None
                loss = torch.nn.functional.smooth_l1_loss(model(xt[j], pt), yt[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
        pred = predict(torch, model, name, x[val], patch[val])
        rows.append({"predictor": name, **metrics(pred, gain[val], p[val], dec[val]),
                     "train_seconds": round(time.perf_counter() - t0, 1)})
        models[name] = model
        print(rows[-1], flush=True)
    print(rows[0])
    out = c.exp_dir(EXP)
    (out / "models").mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        torch.save({"state_dict": model.state_dict(), "in_feats": x.shape[1], "levels": patch.shape[1]},
                   out / "models" / f"{name}.pt")
    mh.write_csv(out / "predict.csv", ("predictor", "mae", "r2", "hit_rate", "decisions", "rows", "train_seconds"),
                 rows)
    return rows


def predict(torch, model, name, x, patch, chunk=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            pt = one_hot(torch, patch[i:i + chunk]) if name == "patch" else None
            out.append(model(torch.as_tensor(x[i:i + chunk]), pt).numpy() * 100.0)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


# --- 3. rules pred_feat / pred_patch

_MODEL = {}


def load_model(name):
    import torch

    if name not in _MODEL:
        torch.set_num_threads(1)
        ck = torch.load(c.exp_dir(EXP) / "models" / f"{name}.pt", weights_only=True)
        Feat, Patch = build_models(torch, ck["in_feats"], ck["levels"])
        model = (Feat if name == "feat" else Patch)()
        model.load_state_dict(ck["state_dict"])
        model.eval()
        _MODEL[name] = (torch, model)
    return _MODEL[name]


class PredRule(HLFirst):
    """pred_<feat|patch>: the shielded candidates and rule-B macro of decision 25, choosing the largest predicted
    gain / P (ties: smaller P, then the smaller cell); home when there is no candidate."""

    def __init__(self, name: str):
        super().__init__("B")
        self.name = name

    def __call__(self, obs, mask, state):
        if state.steps == 0:
            self.macro.reset()
            self.decisions = 0
        if self.needs_decision(state):
            cand = candidates(state, k=c.SEL_K, table=self.table, shield=True)
            self.decisions += 1
            if len(cand.cells):
                torch, model = load_model(self.name)
                x, patches = cand_inputs(state, obs, cand)
                score = predict(torch, model, self.name, x, patches) / cand.p
                keys = [(-float(s), int(pp), tuple(int(v) for v in cell))
                        for s, pp, cell in zip(score, cand.p, cand.cells)]
                self.macro.start(min(range(len(keys)), key=keys.__getitem__), cand)
            else:
                self.macro.start(c.SEL_A_RETURN, cand)
        return self.macro.next_action(state)


def rollout_one(job):
    method, seed, spec = job
    from drone_rl.building import stage_building
    from drone_rl.env import DroneExploreEnv

    b = stage_building(STAGE, seed)
    battery, level = ev.parse_battery(spec, b)
    pol = PredRule(method.split("_", 1)[1])
    trace = run_episode(DroneExploreEnv(), pol, b, battery)
    return ev.to_record(trace, method=method, run=method, pct=None, family=f"stage{STAGE}", level=level, rep=0,
                        sensor_radius=c.SENSOR_RADIUS), pol.decisions


def run_rollout(workers: int) -> list[dict]:
    base = mh.start_meta()
    family = f"stage{STAGE}"
    rows = []
    for method in ("pred_feat", "pred_patch"):
        for level in LEVELS:
            spec = mh.battery_spec(level)
            jobs = [(method, s, spec) for s in sorted(c.SEED_SETS["pre"])]
            with mp.get_context("spawn").Pool(workers) as pool:  # spawn: torch does not survive a fork
                out = pool.map(rollout_one, jobs, chunksize=2)
            recs, decisions = [r for r, _ in out], [d for _, d in out]
            name = c.record_name(method, None, family, "pre", spec)
            path = ev.save_records(recs, name)  # not save_batch: these diagnostic rules are not make_policy specs
            (path.parent / "meta.json").write_text(json.dumps(
                {**base, "policy": method, "family": family, "seedset": "pre", "battery": spec, "reps": 1,
                 "sensor_radius": c.SENSOR_RADIUS, "name": name, "workers": workers, "experiment": EXP,
                 "c_battery": c.C_BATTERY, "models": f"outputs/exp/{EXP}/models/", "decisions": decisions},
                ensure_ascii=False, indent=2, default=str) + "\n")
            s = ev.summarize(recs)
            row = {"method": method, "level": level, "n": s["n"], "return_rate": s["return_rate"],
                   "eff_coverage_mean": s["eff_coverage_mean"], "decisions_mean": statistics.mean(decisions)}
            for ref in REFS:
                row.update({f"vs_{ref}_{k}": v for k, v in paired(
                    recs, ev.load_records(c.record_name(ref, None, family, "pre", spec))).items()})
            rows.append(row)
            print(f"{method} L{level:g}: eff {row['eff_coverage_mean']:.4f} return {row['return_rate']:.3f} | vs gainlos"
                  f" {row['vs_gainlos_mean_diff']:+.4f} [{row['vs_gainlos_ci_low']:+.4f}, {row['vs_gainlos_ci_high']:+.4f}]"
                  f" W/L/T {row['vs_gainlos_win']}/{row['vs_gainlos_loss']}/{row['vs_gainlos_tie']}", flush=True)
    cols = ("method", "level", "n", "return_rate", "eff_coverage_mean", "decisions_mean") + tuple(
        f"vs_{ref}_{k}" for ref in REFS for k in ("mean_diff", "ci_low", "ci_high", "win", "loss", "tie", "p"))
    out = c.exp_dir(EXP)
    mh.write_csv(out / "rollout.csv", cols, rows)
    patch = {r["level"]: r["vs_gainlos_mean_diff"] for r in rows if r["method"] == "pred_patch"}
    feat = {r["level"]: r["vs_gainlos_mean_diff"] for r in rows if r["method"] == "pred_feat"}
    reading = {"pred_patch_minus_gainlos_L025": patch[0.25], "pred_patch_minus_gainlos_mean3": statistics.mean(patch.values()),
               "pred_feat_minus_gainlos_L025": feat[0.25], "pred_feat_minus_gainlos_mean3": statistics.mean(feat.values()),
               "patch_share_L025": patch[0.25] - feat[0.25]}
    reading["row"] = (1 if reading["pred_patch_minus_gainlos_L025"] >= 0.03 and reading["pred_patch_minus_gainlos_mean3"] >= 0.02
                      else 2 if reading["pred_patch_minus_gainlos_L025"] < 0.015 else 3)
    reading["pred_feat_meets_row1"] = feat[0.25] >= 0.03 and reading["pred_feat_minus_gainlos_mean3"] >= 0.02
    (out / "reading.json").write_text(json.dumps(reading, indent=2) + "\n")
    print(json.dumps(reading, indent=2))
    return rows


def write_meta(step: str, **extra) -> None:
    import hashlib

    base = c.run_meta()
    if DATA.exists():
        extra = {"data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), **extra}
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**base, "step": step, "data_file": f"outputs/exp/{EXP}/data.npz", "data_tracked": True,
                       "rebuild": "uv run python scripts/exp06_gain_pred.py collect --workers 4",
                       "stage": STAGE, "episodes": N_EPISODES, "level_range": LEVEL_RANGE, "sample_p": SAMPLE_P,
                       "data_seed": DATA_SEED, "patch": f"{2 * R + 1}x{2 * R + 1} x all levels, outside = blocked",
                       "val_fraction": VAL_FRACTION, "train": TRAIN, **extra},
                      ensure_ascii=False, indent=2, default=str) + "\n"
    (out / f"meta_{step}.json").write_text(text)
    (out / "meta.json").write_text(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("collect", "train", "rollout"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.step == "collect":
        write_meta("collect", summary=run_collect(args.workers))
    elif args.step == "train":
        write_meta("train", results=run_train())
    else:
        write_meta("rollout", results=run_rollout(args.workers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
