"""Map patches around frontier candidates and the fixed gain predictor (02-contracts.md section 12d, decision 26).

Moved from scripts/exp06_gain_pred.py (EXP-06), which now imports this module. Owned by dev2.

- patch_at / cand_patches: the drone's known map around a candidate, 13 x 13 across HEIGHT_MAX levels, codes
  K_UNKNOWN / K_FREE / K_BLOCKED; outside the building and levels the building does not have are K_BLOCKED.
- PatchPredictor: EXP-06's `patch` network (one-hot patch -> small CNN, concatenated with the 21 selection features
  -> MLP -> predicted real gain / 100). Its state_dict matches outputs/exp/exp06_map-patch-gain-prediction/models/
  patch.pt.
- collect_data / train_predictor: EXP-06's data collection (hl_first_b on training-seed buildings, decisions sampled)
  and training, parameterised by seed.

torch is imported here: modules that must stay torch-free (frontier, evaluate) do not import this one.
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
import torch
from torch import nn

from . import contract as c
from .frontier import HLFirst, OracleCandPolicy, candidates, sel_features
from .rollout import run_episode

__all__ = [
    "COLLECT_DEFAULTS", "PATCH_R", "PREDICTOR", "PatchPredictor", "TRAIN_DEFAULTS", "cand_feats", "cand_patches",
    "collect_data", "evaluate_predictor", "load_predictor", "one_hot", "patch_at", "predict_batch", "predict_gain",
    "save_predictor", "train_predictor", "val_buildings",
]

PATCH_R = 6  # patch radius: 13 x 13
PATCH_W = 2 * PATCH_R + 1
N_FEATS = c.SEL_FEATS + c.VEC_DIM  # 21: the 13 selection features of a slot, then the env's vector
PREDICTOR = {"channels": 32, "hidden": 128}  # EXP-06 `patch`
TRAIN_DEFAULTS = {"epochs": 15, "batch": 512, "lr": 1e-3, "loss": "smooth_l1 on gain / 100", "torch_threads": 4,
                  "val_fraction": 0.2}
COLLECT_DEFAULTS = {"stage": 4, "episodes": 500, "level_range": (0.125, 0.75), "sample_p": 0.15}


# --- patches and features

def patch_at(known: np.ndarray, cell) -> np.ndarray:
    """(HEIGHT_MAX, 13, 13) uint8 codes centred on `cell`'s column; outside the grid and missing levels are blocked."""
    known = np.asarray(known)
    pad_z = c.HEIGHT_MAX - known.shape[0]
    if pad_z < 0:
        raise ValueError(f"building height {known.shape[0]} exceeds HEIGHT_MAX {c.HEIGHT_MAX}")
    pk = np.pad(known, ((0, pad_z), (PATCH_R, PATCH_R), (PATCH_R, PATCH_R)), constant_values=c.K_BLOCKED)
    _, y, x = (int(v) for v in cell)
    return pk[:, y:y + PATCH_W, x:x + PATCH_W].astype(np.uint8)


def cand_patches(state: c.ExploreState, cand) -> np.ndarray:
    """(SEL_K, HEIGHT_MAX, 13, 13) uint8; slot i is patch_at(known, candidate i), empty slots all 0."""
    out = np.zeros((c.SEL_K, c.HEIGHT_MAX, PATCH_W, PATCH_W), dtype=np.uint8)
    for i, cell in enumerate(cand.cells[:c.SEL_K]):
        out[i] = patch_at(state.known, cell)
    return out


def cand_feats(cand, state: c.ExploreState, vec) -> np.ndarray:
    """(n, 21) float32: each candidate's 13 selection features, then the env's 8-entry vector."""
    n = min(len(cand.cells), c.SEL_K)
    feats = sel_features(cand, state).reshape(c.SEL_K, c.SEL_FEATS)[:n]
    v = np.repeat(np.asarray(vec, dtype=np.float32).reshape(1, -1), n, axis=0)
    return np.concatenate([feats, v], axis=1).astype(np.float32)


def one_hot(patch_u8) -> torch.Tensor:
    """(N, D, 13, 13) codes -> (N, 3 * D, 13, 13) float: channel 3 * z + code (K_UNKNOWN 0, K_FREE 1, K_BLOCKED 2)."""
    t = torch.as_tensor(np.asarray(patch_u8), dtype=torch.long)
    oh = torch.nn.functional.one_hot(t, 3).permute(0, 1, 4, 2, 3)  # N, D, 3, H, W
    return oh.reshape(t.shape[0], -1, t.shape[2], t.shape[3]).float()


# --- the predictor

class PatchPredictor(nn.Module):
    """EXP-06 `patch`: forward(feats21, patch_onehot) -> predicted gain / 100 (multiply by 100 for cells)."""

    def __init__(self, in_feats: int = N_FEATS, levels: int = c.HEIGHT_MAX, channels: int = PREDICTOR["channels"],
                 hidden: int = PREDICTOR["hidden"]):
        super().__init__()
        ch = channels
        self.conv = nn.Sequential(nn.Conv2d(3 * levels, ch, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(ch * 16 + in_feats, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                  nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, patch):
        return self.head(torch.cat([self.conv(patch), x], dim=1)).squeeze(-1)


def save_predictor(model: PatchPredictor, path) -> None:
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "in_feats": N_FEATS, "levels": c.HEIGHT_MAX}, path)


def load_predictor(path) -> PatchPredictor:
    """The predictor saved at `path` (EXP-06 format), in eval mode with frozen weights."""
    ck = torch.load(path, weights_only=True)
    model = PatchPredictor(ck["in_feats"], ck["levels"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


def predict_batch(model: PatchPredictor, x: np.ndarray, patch: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Predicted gains (cells) for rows of 21 features and their uint8 patches."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            out.append(model(torch.as_tensor(x[i:i + chunk]), one_hot(patch[i:i + chunk])).numpy() * 100.0)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def predict_gain(model: PatchPredictor, cand, state: c.ExploreState, vec) -> np.ndarray:
    """(n,) predicted real gain of each of the n candidates."""
    n = min(len(cand.cells), c.SEL_K)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return predict_batch(model, cand_feats(cand, state, vec), cand_patches(state, cand)[:n])


# --- data (EXP-06 `collect`)

class _Collector(HLFirst):
    def __init__(self, oracle: OracleCandPolicy, rng, sample_p: float):
        super().__init__("B")
        self.oracle, self.rng, self.sample_p, self.rows = oracle, rng, sample_p, []

    def __call__(self, obs, mask, state):
        deciding = state.steps == 0 or self.needs_decision(state)
        if deciding and self.rng.random() < self.sample_p:
            cand = candidates(state, k=c.SEL_K, table=self.table, shield=True)
            if len(cand.cells):
                n = len(cand.cells)
                x = cand_feats(cand, state, obs["vec"])
                patches = cand_patches(state, cand)[:n]
                gain = self.oracle.gains(state.known, cand.cells)
                self.rows.append((x, patches, gain, cand.p.copy(), cand.los_gain.copy()))
        return super().__call__(obs, mask, state)


def _collect_one(job):
    idx, seed, level, data_seed, stage, sample_p = job
    from .building import stage_building
    from .env import DroneExploreEnv

    b = stage_building(stage, seed)
    oracle = OracleCandPolicy(c.SEL_K)
    oracle.begin(b)
    pol = _Collector(oracle, np.random.default_rng([data_seed, seed]), sample_p)
    run_episode(DroneExploreEnv(), pol, b, c.battery_for(b, level))
    return idx, pol.rows


def collect_data(*, data_seed: int, episodes: int = COLLECT_DEFAULTS["episodes"], workers: int = 4,
                 stage: int = COLLECT_DEFAULTS["stage"], level_range=COLLECT_DEFAULTS["level_range"],
                 sample_p: float = COLLECT_DEFAULTS["sample_p"]) -> dict:
    """EXP-06's collection: hl_first_b on `episodes` training-seed buildings (seeds and levels drawn from
    default_rng(data_seed)), each decision kept with probability sample_p, every candidate of a kept decision a row:
    x (21 features), patch, gain (the oracle's real gain), p, los_gain, building index, decision index."""
    rng = np.random.default_rng(data_seed)
    seeds = rng.integers(*c.TRAIN_SEED_RANGE, size=episodes)
    levels = rng.uniform(*level_range, size=episodes)
    jobs = [(i, int(s), float(lv), data_seed, stage, sample_p) for i, (s, lv) in enumerate(zip(seeds, levels))]
    t0 = time.perf_counter()
    if workers == 1:
        out = [_collect_one(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:  # spawn: this module has imported torch
            out = pool.map(_collect_one, jobs, chunksize=4)
    X, P, G, PP, LG, B, D = [], [], [], [], [], [], []
    dec = 0
    for idx, rows in sorted(out, key=lambda t: t[0]):
        for x, patches, gain, p, lg in rows:
            X.append(x), P.append(patches), G.append(gain), PP.append(p), LG.append(lg)
            B.append(np.full(len(gain), idx)), D.append(np.full(len(gain), dec))
            dec += 1
    empty_patch = np.zeros((0, c.HEIGHT_MAX, PATCH_W, PATCH_W), dtype=np.uint8)
    return {"x": np.concatenate(X) if X else np.zeros((0, N_FEATS), np.float32),
            "patch": np.concatenate(P) if P else empty_patch,
            "gain": np.concatenate(G).astype(np.int32) if G else np.zeros(0, np.int32),
            "p": np.concatenate(PP).astype(np.int32) if PP else np.zeros(0, np.int32),
            "los_gain": np.concatenate(LG).astype(np.int32) if LG else np.zeros(0, np.int32),
            "building": np.concatenate(B).astype(np.int32) if B else np.zeros(0, np.int32),
            "decision": np.concatenate(D).astype(np.int32) if D else np.zeros(0, np.int32),
            "seed": seeds.astype(np.int64), "level": levels, "seconds": np.array(time.perf_counter() - t0)}


# --- training and evaluation (EXP-06 `train`)

def val_buildings(data: dict, val_seed: int, fraction: float = TRAIN_DEFAULTS["val_fraction"]) -> np.ndarray:
    """Boolean mask of the rows whose building is in the validation share (buildings split, not rows)."""
    n_build = int(np.asarray(data["building"]).max()) + 1
    val_b = np.random.default_rng(val_seed).permutation(n_build)[: int(round(fraction * n_build))]
    return np.isin(data["building"], val_b)


def train_predictor(data: dict, *, seed: int, val_seed: int, epochs: int = TRAIN_DEFAULTS["epochs"],
                    batch: int = TRAIN_DEFAULTS["batch"], lr: float = TRAIN_DEFAULTS["lr"],
                    threads: int = TRAIN_DEFAULTS["torch_threads"]) -> PatchPredictor:
    """EXP-06's training of `patch` on the training buildings (val_buildings(data, val_seed) are held out):
    Adam, smooth L1 on gain / 100, per-epoch shuffles from default_rng([seed, epoch]), torch seed `seed`."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    x, patch, gain = np.asarray(data["x"]), np.asarray(data["patch"]), np.asarray(data["gain"], dtype=np.float32)
    train = np.flatnonzero(~val_buildings(data, val_seed))
    model = PatchPredictor(x.shape[1], patch.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt, yt = torch.as_tensor(x), torch.as_tensor(gain / 100.0)
    for epoch in range(epochs):
        model.train()
        perm = np.random.default_rng([seed, epoch]).permutation(train)
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            loss = torch.nn.functional.smooth_l1_loss(model(xt[j], one_hot(patch[j])), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def evaluate_predictor(pred: np.ndarray, data: dict, mask: np.ndarray) -> dict:
    """EXP-06's metrics on the rows in `mask`: MAE, R² and the share of decisions whose largest predicted
    gain / P is a largest real gain / P."""
    gain = np.asarray(data["gain"], dtype=np.float32)[mask]
    p = np.asarray(data["p"], dtype=np.float32)[mask]
    decision = np.asarray(data["decision"])[mask]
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
