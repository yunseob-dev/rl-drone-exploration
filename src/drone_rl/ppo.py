"""MaskablePPO training with a curriculum, and loading a trained policy. SB3 and torch are imported only here.

Contract: docs/dev/02-contracts.md, section 12; flows 10 and 11 of docs/dev/03-flows.md.
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from torch import nn

from . import contract as c
from .env import DroneExploreEnv, StageSampler

__all__ = ["Curriculum", "SmallCNN", "load_policy", "make_model", "train"]

# DRAFT settings (section 12); the orchestrator fixes them after the training trial.
GAMMA = 1.0
N_STEPS = 1024
BATCH_SIZE = 256
N_EPOCHS = 10
ENT_COEF = 0.01
TORCH_THREADS = 2
FEATURES_DIM = 128

# High-level (decision 24) settings, DRAFT; chosen by dev1 for episodes of tens of decisions (see train docstring).
HL_SETTINGS = dict(gamma=1.0, n_steps=256, batch_size=256, n_epochs=10, ent_coef=0.01, learning_rate=3e-4)
HL_NET_ARCH = [128, 128]

# Selection-only (decision 25, 2.4) settings, DRAFT. IMITATION: the imitation stage (dev1's details, see imitate).
SEL_SETTINGS = dict(gamma=1.0, n_steps=256, batch_size=256, n_epochs=5, ent_coef=0.003, learning_rate=1e-4,
                    target_kl=0.02)
IMITATION = dict(episodes=2000, epochs=30, batch_size=256, learning_rate=1e-3, smoothing=0.1, value_coef=0.5,
                 workers=1)  # workers > 1: episodes collected in that many processes (collect_first_parallel)
# Map-patch policy (decision 26, 12d) value pretraining, DRAFT (dev1's details): 0 % rule episodes, a share of the
# decisions kept for the value regression (memory), k chosen so the top candidate's probability averages K_TARGET.
MAP_PRETRAIN = dict(episodes=500, sample_p=0.3, epochs=20, batch_size=256, learning_rate=1e-3, workers=1)
K_TARGET = 0.9


class SmallCNN(BaseFeaturesExtractor):
    """map (3 * height_max, VIEW, VIEW) through a small CNN, vec (VEC_DIM,) through a linear layer -> FEATURES_DIM."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = FEATURES_DIM):
        super().__init__(observation_space, features_dim)
        ch = observation_space["map"].shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, *observation_space["map"].shape)).shape[1]
        n_vec = observation_space["vec"].shape[0]
        self.vec = nn.Sequential(nn.Linear(n_vec, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(n_flat + 32, features_dim), nn.ReLU())

    def forward(self, obs: dict) -> torch.Tensor:
        return self.head(torch.cat([self.cnn(obs["map"].float()), self.vec(obs["vec"].float())], dim=1))


class Curriculum:
    """Promotion bookkeeping, free of SB3 so that it can be tested with made-up episode results.

    Only episodes whose info["stage"] is the current stage count. Promotion is judged only on a full window of
    PROMOTE_WINDOW episodes; it needs both the return rate and the mean effective coverage; the last stage of
    `stages` never promotes. The window is emptied on promotion.
    """

    def __init__(self, stages):
        self.stages = tuple(int(k) for k in stages)
        self.idx = 0
        self.window: deque = deque(maxlen=c.PROMOTE_WINDOW)

    @property
    def stage(self) -> int:
        return self.stages[self.idx]

    def add(self, info: dict, ep_len: int, ep_reward: float) -> int | None:
        """Count one finished episode; returns the new stage when this episode triggers a promotion."""
        if info.get("stage") != self.stage:
            return None
        cov = float(info["coverage"])
        ok = bool(info["success"])
        self.window.append((ok, cov if ok else 0.0, cov, int(ep_len), float(ep_reward)))
        if len(self.window) < c.PROMOTE_WINDOW or self.idx == len(self.stages) - 1:
            return None
        rate = np.mean([w[0] for w in self.window])
        eff = np.mean([w[1] for w in self.window])
        if rate >= c.PROMOTE_RETURN_RATE and eff >= c.PROMOTE_COVERAGE[self.stage]:
            self.idx += 1
            self.window.clear()
            return self.stage
        return None

    def means(self) -> dict:
        """Window means for the training log; empty strings when no episode of the current stage finished yet."""
        keys = ("return_rate", "eff_coverage_mean", "coverage_mean", "ep_len_mean", "ep_reward_mean")
        if not self.window:
            return {k: "" for k in keys}
        arr = np.array(self.window, dtype=float)
        return {k: float(arr[:, i].mean()) for i, k in enumerate(keys)}


class _TrainCallback(BaseCallback):
    """Feeds finished episodes to the curriculum, writes one log row per rollout, saves the 25 / 50 % checkpoints."""

    def __init__(self, run: str, curriculum: Curriculum, total_steps: int, on_checkpoint=None, *,
                 after_pct: int = 0, episodes: int = 0, elapsed: float = 0.0, extra_state: dict | None = None,
                 resume_every: int | None = None, on_resume_save=None, start_step: int = 0):
        super().__init__()
        self.extra_state = dict(extra_state or {})
        self.run, self.cur, self.total = run, curriculum, total_steps
        self.on_checkpoint = on_checkpoint
        self.pending = [p for p in c.CHECKPOINT_PCTS if after_pct < p < 100]
        self.last_pct = after_pct  # the newest pct checkpoint already written (resume_latest records it)
        self.resume_every = int(resume_every) if resume_every else None
        self.on_resume_save = on_resume_save
        self.last_resume_save = start_step
        self.episodes = episodes
        self.elapsed0 = elapsed  # seconds already spent before a resume
        self.t0 = time.perf_counter()
        self.log_path = c.train_log_path(run)

    def elapsed(self) -> float:
        return self.elapsed0 + time.perf_counter() - self.t0

    def state(self) -> dict:
        """What --resume needs besides the model: curriculum, episode count, time spent."""
        return {**self.extra_state,
                "num_timesteps": int(self.num_timesteps), "stage_idx": self.cur.idx, "stages": list(self.cur.stages),
                "window": [list(w) for w in self.cur.window], "episodes": self.episodes, "elapsed": self.elapsed(),
                "last_pct": self.last_pct}

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self.ep_rew = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=int)
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        rewards, dones, infos = self.locals["rewards"], self.locals["dones"], self.locals["infos"]
        self.ep_rew += rewards
        self.ep_len += 1
        for i in np.flatnonzero(dones):
            self.episodes += 1
            new = self.cur.add(infos[i], self.ep_len[i], self.ep_rew[i])
            if new is not None:
                self.training_env.env_method("set_stage", new, c.MIX_PREV)
                if self.verbose:
                    print(f"[{self.run}] step {self.num_timesteps}: promoted to stage {new}", flush=True)
            self.ep_rew[i], self.ep_len[i] = 0.0, 0
        while self.pending and self.num_timesteps >= self.pending[0] * self.total / 100:
            pct = self.pending.pop(0)
            self.last_pct = pct
            _save(self.model, self.run, pct, self.on_checkpoint, self.state())
        if self.resume_every and self.num_timesteps - self.last_resume_save >= self.resume_every:
            self.last_resume_save = int(self.num_timesteps)
            _save_resume(self.model, self.run, self.state(), self.on_resume_save)
        return True

    def _on_rollout_end(self) -> None:
        s = c.stage(self.cur.stage)
        row = {"global_step": self.num_timesteps, "episodes": self.episodes, "curriculum_stage": s["stage"],
               "size": s["size"], "height": s["height"], **self.cur.means(),
               "fps": self.num_timesteps / max(self.elapsed(), 1e-9)}
        with open(self.log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=c.TRAIN_LOG_COLUMNS).writerow(row)


def _state_path(run: str, pct: int) -> Path:
    return c.checkpoint_path(run, pct).with_suffix(".json")


def resume_path(run: str) -> Path:
    """The resume-only checkpoint (train(..., resume_every=N)): never evaluated, never chosen."""
    return c.checkpoint_path(run, 0).parent / "resume_latest.zip"


def _save_resume(model, run: str, state: dict, on_resume_save=None) -> Path:
    """Overwrite resume_latest.{zip,json} atomically (a crash mid-save leaves the previous pair intact)."""
    path = resume_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip, tmp_json = path.with_name("resume_latest.tmp.zip"), path.with_name("resume_latest.tmp.json")
    model.save(tmp_zip)
    tmp_json.write_text(json.dumps(state, indent=1) + "\n")
    os.replace(tmp_zip, path)
    os.replace(tmp_json, path.with_suffix(".json"))
    if on_resume_save is not None:
        on_resume_save(run, path)
    return path


def _save(model, run: str, pct: int, on_checkpoint=None, state: dict | None = None) -> Path:
    """Save the model and, next to it (ckpt_pNNN.json), the training state that --resume reads."""
    path = c.checkpoint_path(run, pct)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    _state_path(run, pct).write_text(json.dumps(state or {}, indent=1) + "\n")
    if on_checkpoint is not None:
        on_checkpoint(run, pct, path)
    return path


def _make_env(k: int, kind: str = "cnn", redecide: str = "A", **env_kwargs) -> Callable:
    def thunk():
        sampler = StageSampler(k, levels=env_kwargs.get("stage_levels"))
        if kind == "sel":
            from .select import SelectEnv
            return SelectEnv(sampler, redecide=redecide, **env_kwargs)
        if kind == "map":
            from .mapsel import MapSelectEnv
            return MapSelectEnv(sampler, redecide=redecide, **env_kwargs)
        if kind == "hl":
            from .macro import HighLevelEnv
            return HighLevelEnv(sampler, **env_kwargs)
        return DroneExploreEnv(sampler, **env_kwargs)
    return thunk


def make_hl_model(env, seed: int = 0, **overrides) -> MaskablePPO:
    """MaskablePPO with an MLP over the (HL_OBS_DIM,) decision vector and the DRAFT HL_SETTINGS."""
    kw = dict(HL_SETTINGS, seed=seed, device="cpu", verbose=0, policy_kwargs=dict(net_arch=HL_NET_ARCH))
    kw.update(overrides)
    return MaskablePPO("MlpPolicy", env, **kw)


def make_model(env, seed: int = 0, **overrides) -> MaskablePPO:
    """MaskablePPO with the DRAFT settings of section 12 and SmallCNN."""
    kw = dict(gamma=GAMMA, n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS, ent_coef=ENT_COEF,
              seed=seed, device="cpu", verbose=0,
              policy_kwargs=dict(features_extractor_class=SmallCNN, normalize_images=False,
                                 features_extractor_kwargs=dict(features_dim=FEATURES_DIM)))
    kw.update(overrides)
    return MaskablePPO("MultiInputPolicy", env, **kw)


def make_sel_model(env, seed: int = 0, **overrides) -> MaskablePPO:
    """MaskablePPO with the shared candidate scorer (select.SelPolicyNet) and the DRAFT SEL_SETTINGS."""
    from .select import SelPolicyNet

    kw = dict(SEL_SETTINGS, seed=seed, device="cpu", verbose=0)
    kw.update(overrides)
    return MaskablePPO(SelPolicyNet, env, **kw)


def collect_first(n_episodes: int, stage_k: int, *, stage_levels=None, redecide: str = "A", seed: int = 0):
    """Roll hl_first (always candidate 0, return only when there is none) on SelectEnv for n_episodes training-seed
    buildings of stage_k. Returns (obs (N, SEL_OBS_DIM), masks (N, SEL_N_ACTIONS), labels (N,), rewards-to-go
    (N,), episode returns list). The sampler draws from the env's np_random, seeded once with `seed`."""
    from .select import SelectEnv

    env = SelectEnv(StageSampler(stage_k, levels=stage_levels), redecide=redecide)
    obs_l, mask_l, lab_l, rtg_l, ep_ret = [], [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        rews = []
        while True:
            m = env.action_masks()
            a = 0 if m[0] else c.SEL_A_RETURN
            obs_l.append(obs)
            mask_l.append(m)
            lab_l.append(a)
            obs, r, term, trunc, _ = env.step(a)
            rews.append(r)
            if term or trunc:
                break
        rtg_l.extend(np.cumsum(rews[::-1])[::-1].tolist())  # gamma = 1
        ep_ret.append(float(sum(rews)))
    return (np.array(obs_l, dtype=np.float32), np.array(mask_l, dtype=bool), np.array(lab_l, dtype=np.int64),
            np.array(rtg_l, dtype=np.float32), ep_ret)


def _collect_chunk(args):
    n, stage_k, stage_levels, redecide, seed = args
    return collect_first(n, stage_k, stage_levels=stage_levels, redecide=redecide, seed=seed)


def collect_first_parallel(n_episodes: int, stage_k: int, *, stage_levels=None, redecide: str = "A", seed: int = 0,
                           workers: int = 1):
    """collect_first split over `workers` processes. Worker i rolls its share of the episodes with seed
    seed * 100 + i; the chunks are concatenated in worker order, so the data depends only on (seed, workers).
    workers == 1 is exactly collect_first(..., seed=seed)."""
    if workers <= 1:
        return collect_first(n_episodes, stage_k, stage_levels=stage_levels, redecide=redecide, seed=seed)
    from concurrent.futures import ProcessPoolExecutor

    shares = [n_episodes // workers + (1 if i < n_episodes % workers else 0) for i in range(workers)]
    jobs = [(n, stage_k, stage_levels, redecide, seed * 100 + i) for i, n in enumerate(shares) if n > 0]
    with ProcessPoolExecutor(len(jobs)) as ex:
        parts = list(ex.map(_collect_chunk, jobs))
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]),
            [x for p in parts for x in p[4]])


def imitate(model, data, *, epochs: int, batch_size: int, learning_rate: float, smoothing: float,
            value_coef: float, seed: int = 0) -> dict:
    """Supervised start (decision 25, 2.4.1): the policy learns the labels with label smoothing over the legal
    actions, the value regresses the rewards-to-go. Returns the metrics recorded in meta.json."""
    obs, masks, labels, rtg, ep_ret = data
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=learning_rate)
    gen = torch.Generator().manual_seed(seed)
    o, m, y, g = (torch.as_tensor(obs), torch.as_tensor(masks), torch.as_tensor(labels), torch.as_tensor(rtg))
    legal = m.float()
    target = (1.0 - smoothing) * torch.nn.functional.one_hot(y, c.SEL_N_ACTIONS).float()
    target += smoothing * legal / legal.sum(dim=1, keepdim=True)
    n = len(o)

    def heads(idx):
        feats = pol.extract_features(o[idx], pol.features_extractor) if hasattr(pol, "features_extractor") else o[idx]
        logits, vf = pol.mlp_extractor(feats)
        logits = logits.masked_fill(~m[idx], -1e8)
        return logits, pol.value_net(vf).squeeze(-1)

    pol.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits, v = heads(idx)
            pi_loss = -(target[idx] * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
            v_loss = torch.nn.functional.mse_loss(v, g[idx])
            loss = pi_loss + value_coef * v_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    pol.eval()
    with torch.no_grad():
        logits, v = heads(torch.arange(n))
        pred = logits.argmax(dim=1)
        has_cand = m[:, 0]
        acc = float((pred[has_cand] == 0).float().mean()) if bool(has_cand.any()) else 1.0
        pi_loss = float(-(target * torch.log_softmax(logits, dim=1)).sum(dim=1).mean())
        v_mse = float(torch.nn.functional.mse_loss(v, g))
    return {"decisions": int(n), "decisions_with_candidates": int(has_cand.sum()), "episodes": len(ep_ret),
            "mean_episode_return": float(np.mean(ep_ret)), "accuracy_first": acc, "policy_loss": pi_loss,
            "value_mse": v_mse, "settings": dict(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                                                 smoothing=smoothing, value_coef=value_coef, optimizer="Adam")}


def make_map_model(env, seed: int = 0, *, predictor: str, k: float, **overrides) -> MaskablePPO:
    """MaskablePPO over mapsel.MapPolicyNet (frozen predictor + zero-started residual + value), SEL_SETTINGS."""
    from .mapsel import MapPolicyNet

    kw = dict(SEL_SETTINGS, seed=seed, device="cpu", verbose=0, policy_kwargs=dict(predictor_path=str(predictor),
                                                                                    k=float(k)))
    kw.update(overrides)
    return MaskablePPO(MapPolicyNet, env, **kw)


def _collect_map_chunk(args):
    n, stage_k, stage_levels, redecide, seed, predictor, sample_p = args
    from .mapsel import MapSelectEnv, _parts, load_predictor, pred_choice, resolve

    torch.set_num_threads(1)  # one thread per collecting process; more only oversubscribe the CPUs
    pred = load_predictor(resolve(predictor))
    env = MapSelectEnv(StageSampler(stage_k, levels=stage_levels), redecide=redecide)
    rng = np.random.default_rng([seed, 11])
    feats, patches, rtg, scores, valids, ep_ret = [], [], [], [], [], []
    for ep in range(n):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        kept, rews = [], []
        while True:
            a, _ = pred_choice(pred, obs)
            m = env.action_masks()
            if m[0]:
                f = torch.cat([torch.as_tensor(obs["feat"])[None], torch.as_tensor(obs["patch"])[None].float()
                               .flatten(1)], dim=1)
                with torch.no_grad():
                    sc = _parts(pred, f)[0][0].numpy()
                scores.append(sc.astype(np.float32))
                valids.append(m[: c.SEL_K].copy())
            keep = rng.random() < sample_p
            if keep:
                feats.append(obs["feat"])
                patches.append(obs["patch"])
            kept.append(keep)
            obs, r, term, trunc, _ = env.step(a)
            rews.append(r)
            if term or trunc:
                break
        togo = np.cumsum(rews[::-1])[::-1]
        rtg.extend(float(t) for t, k_ in zip(togo, kept) if k_)
        ep_ret.append(float(sum(rews)))
    return feats, patches, rtg, scores, valids, ep_ret


def collect_map(n_episodes: int, stage_k: int, *, stage_levels=None, redecide: str = "B", seed: int = 0,
                predictor: str, sample_p: float, workers: int = 1):
    """Roll the 0 % rule (largest predicted gain / P) on training-seed buildings. Returns a dict with the kept
    decisions' observations and rewards-to-go (value pretraining) and every real decision's normalised scores
    (choosing k). Worker i uses seed * 100 + i (workers == 1: seed)."""
    shares = [n_episodes // workers + (1 if i < n_episodes % workers else 0) for i in range(workers)]
    jobs = [(n, stage_k, stage_levels, redecide, seed if workers == 1 else seed * 100 + i, predictor, sample_p)
            for i, n in enumerate(shares) if n > 0]
    if len(jobs) == 1:
        parts = [_collect_map_chunk(jobs[0])]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(len(jobs)) as ex:
            parts = list(ex.map(_collect_map_chunk, jobs))
    cat = lambda i, dt: np.array([x for p in parts for x in p[i]], dtype=dt)  # noqa: E731
    return {"feat": cat(0, np.float32).reshape(-1, c.SEL_OBS_DIM), "patch": cat(1, np.uint8),
            "rtg": cat(2, np.float32), "scores": cat(3, np.float32).reshape(-1, c.SEL_K),
            "valid": cat(4, bool).reshape(-1, c.SEL_K), "episode_returns": [x for p in parts for x in p[5]]}


def choose_k(scores: np.ndarray, valid: np.ndarray, target: float = K_TARGET) -> tuple[float, float]:
    """k such that the mean top-candidate probability of softmax(k * score) over the valid slots is `target`
    (bisection; decisions with one candidate always give 1 and are left out). Returns (k, achieved mean)."""
    multi = valid.sum(axis=1) > 1
    s, v = scores[multi], valid[multi]

    def top(k):
        z = np.where(v, k * s, -np.inf)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return float((e.max(axis=1) / e.sum(axis=1)).mean())

    lo, hi = 0.0, 1.0
    while top(hi) < target and hi < 1e4:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if top(mid) < target else (lo, mid)
    return hi, top(hi)


def pretrain_value(model, data, *, epochs: int, batch_size: int, learning_rate: float, seed: int = 0) -> dict:
    """Fit the value head (MapNet.value + value_net) to the rewards-to-go of the 0 % rule; the actor is untouched.

    The value only sees [context, vec], and the context comes from the frozen predictor, so it is computed once
    (in chunks) and the small value head is trained on the cached inputs (the same as recomputing every epoch)."""
    from .mapsel import _parts

    pol = model.policy
    net = pol.mlp_extractor
    g = torch.as_tensor(data["rtg"])
    n = len(g)
    ctx_l = []
    with torch.no_grad():
        for i in range(0, n, 512):
            obs = {"feat": torch.as_tensor(data["feat"][i:i + 512]),
                   "patch": torch.as_tensor(data["patch"][i:i + 512]).float()}
            _, _, ctx, vec = _parts(net.predictor, pol.extract_features(obs, pol.vf_features_extractor))
            ctx_l.append(torch.cat([ctx, vec], dim=-1))
    x = torch.cat(ctx_l)
    params = list(net.value.parameters()) + list(pol.value_net.parameters())
    opt = torch.optim.Adam(params, lr=learning_rate)
    gen = torch.Generator().manual_seed(seed)

    def value(idx):
        return pol.value_net(net.value(x[idx])).squeeze(-1)

    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = torch.nn.functional.mse_loss(value(idx), g[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        mse = float(torch.nn.functional.mse_loss(value(torch.arange(n)), g))
    return {"samples": int(n), "value_mse": mse, "rtg_var": float(g.var()),
            "settings": dict(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, optimizer="Adam",
                             cached_context=True)}


def train(run: str, *, stages=(1, 2, 3, 4), total_steps: int, seed: int = 0, n_envs: int = 4,
          vec_env: str = "dummy", on_checkpoint=None, resume: bool = False, meta_extra: dict | None = None,
          landing_bonus: float = 0.0, outage_keep: float = 0.0, init_from: str | None = None,
          kind: str = "cnn", stage_levels: dict | None = None, redecide: str = "A",
          imitation: dict | None = None, predictor: str | None = None, map_pretrain: dict | None = None,
          zero_only: bool = False, resume_every: int | None = None, on_resume_save=None,
          map_k: float | None = None, unfreeze_predictor: bool = False, **model_overrides) -> None:
    """Train `run` through `stages`; checkpoints at CHECKPOINT_PCTS, one log row per rollout.

    vec_env ("dummy" | "subproc"), on_checkpoint(run, pct, path) and resume are additions with defaults: the training
    script uses on_checkpoint to commit and push each checkpoint. model_overrides go to MaskablePPO (tests only).
    meta_extra is merged into meta.json (probe runs record what they changed there).
    landing_bonus / outage_keep go to every DroneExploreEnv (training-only reward variants, decision 22).
    init_from="<run>:<pct>" starts a new run from that checkpoint's model and its curriculum stage and window;
    the new run counts its own total_steps from 0.
    kind="hl" trains the high-level policy (macro.HighLevelEnv, MLP, HL_SETTINGS); steps and episode lengths in
    the log are then decisions, not primitive moves.
    stage_levels={stage: (low, high)} overrides that stage's battery interval for this run only (EXP-04);
    contract.STAGES is untouched, promotion and mixing rules are unchanged.
    kind="sel" (decision 25, 12c) trains the selection-only policy on SelectEnv with the given redecide rule:
    the imitation stage (collect_first + imitate, IMITATION settings, `imitation` overrides) makes the 0 %
    checkpoint, then MaskablePPO continues with SEL_SETTINGS. Use one stage, e.g. stages=(2,).
    kind="map" (decision 26, 12d) adds the map patches and the frozen gain predictor at `predictor`: the 0 % rule's
    episodes (collect_map) fix k (choose_k) and pretrain the value (pretrain_value, MAP_PRETRAIN), that model is the
    0 % checkpoint, then MaskablePPO with SEL_SETTINGS. zero_only stops after the 0 % checkpoint (gate 1); the
    same command with resume=True later continues from it.
    resume=True continues from the latest checkpoint of `run` (model, curriculum stage and window, episode count);
    rows of train.csv written after that checkpoint are dropped.
    resume_every=N also overwrites checkpoints/<run>/resume_latest.{zip,json} every N steps (decisions for sel / map),
    calling on_resume_save(run, path) after each; resume=True then continues from whichever of resume_latest and the
    newest pct checkpoint has more steps. resume_latest is for continuing only: never evaluated or chosen. With
    resume_every=None nothing changes. The environments are reseeded with
    seed + checkpoint step, so a resumed run is reproducible but not identical to an uninterrupted one.
    map_k / unfreeze_predictor (kind="map" with init_from only, EXP-08; the same command with resume=True continues
    from the run's own checkpoints and only checks they match): the new run's 0 % checkpoint is the source
    checkpoint with k replaced and / or the predictor's weights made trainable (and put in the optimizer). The
    residual is untouched, so with a zero residual the deterministic choice does not depend on k. model_overrides
    (e.g. learning_rate, ent_coef, target_kl) replace the stored PPO settings of an init_from model. Both and the
    resulting k are written to meta.json and every checkpoint's state file.
    """
    torch.set_num_threads(TORCH_THREADS)
    stages = tuple(int(k) for k in stages)
    cls = {"dummy": DummyVecEnv, "subproc": SubprocVecEnv}[vec_env]
    log = c.train_log_path(run)
    log.parent.mkdir(parents=True, exist_ok=True)
    args = dict(run=run, stages=list(stages), total_steps=total_steps, seed=seed, n_envs=n_envs, vec_env=vec_env,
                torch_threads=TORCH_THREADS,
                kind=kind, redecide=redecide if kind in ("sel", "map") else None, predictor=predictor,
                settings={**(dict(SEL_SETTINGS) if kind in ("sel", "map") else
                             dict(HL_SETTINGS, net_arch=HL_NET_ARCH) if kind == "hl" else
                             dict(gamma=GAMMA, n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
                                  ent_coef=ENT_COEF)), **model_overrides},
                landing_bonus=landing_bonus, outage_keep=outage_keep, init_from=init_from,
                **({"map_k": map_k, "unfreeze_predictor": bool(unfreeze_predictor)} if kind == "map" else {}),
                stage_levels={str(k): list(v) for k, v in (stage_levels or {}).items()} or None,
                **(meta_extra or {}))
    if kind not in ("cnn", "hl", "sel", "map"):
        raise ValueError(f"kind must be 'cnn', 'hl', 'sel' or 'map', got {kind!r}")
    env_kwargs = dict(kind=kind, landing_bonus=landing_bonus, outage_keep=outage_keep, stage_levels=stage_levels)
    extra_state = {}
    if kind in ("sel", "map"):
        if redecide not in c.SEL_REDECIDE:
            raise ValueError(f"redecide must be one of {c.SEL_REDECIDE}")
        env_kwargs["redecide"] = redecide
        extra_state = {"kind": kind, "redecide": redecide}
    if kind == "map":
        if not predictor:
            raise ValueError("kind='map' needs predictor=<path to the gain predictor>")
        extra_state["predictor"] = str(predictor)
    if (map_k is not None or unfreeze_predictor) and (kind != "map" or init_from is None):
        raise ValueError("map_k / unfreeze_predictor need kind='map' and init_from")
    found = _resume_source(run) if resume else None
    if resume and found is None:
        raise FileNotFoundError(f"no checkpoint with a state file to resume {run} from")
    if found is not None and found[0] == 100:
        print(f"[{run}] already finished (100% checkpoint exists)", flush=True)
        return
    cur = Curriculum(stages)
    if found is None:
        if init_from is not None:
            src_run, src_pct = init_from.rsplit(":", 1)
            src = json.loads(_state_path(src_run, int(src_pct)).read_text())
            src_stage = src["stages"][src["stage_idx"]]
            if src_stage not in stages:
                raise ValueError(f"{init_from} is on stage {src_stage}, not in {list(stages)}")
            cur.idx = stages.index(src_stage)
            cur.window.extend(tuple(w) for w in src["window"])
        venv = cls([_make_env(cur.stage, **env_kwargs) for _ in range(n_envs)])
        if cur.idx > 0:
            venv.env_method("set_stage", cur.stage, c.MIX_PREV)
        venv.seed(seed)  # env i resets with seed + i first; afterwards its own np_random continues
        c.write_run_meta(log.parent, **args)
        with open(log, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=c.TRAIN_LOG_COLUMNS).writeheader()
        if init_from is not None:
            model = MaskablePPO.load(str(c.checkpoint_path(src_run, int(src_pct))), env=venv, device="cpu",
                                     seed=seed, **model_overrides)
            model.set_random_seed(seed)
            model.num_timesteps = 0  # the new run counts its own steps
            if kind == "map" and (map_k is not None or unfreeze_predictor):
                model.policy.set_map(k=map_k, unfreeze_predictor=True if unfreeze_predictor else None,
                                     lr=model.lr_schedule(1))
                model.policy_kwargs = {**model.policy_kwargs, "k": model.policy._k,
                                       "unfreeze_predictor": model.policy._unfreeze}
            print(f"[{run}] initialised from {init_from} (stage {cur.stage}, window {len(cur.window)})", flush=True)
        elif kind == "sel":
            model = make_sel_model(venv, seed=seed, **model_overrides)
            imit = {**IMITATION, **(imitation or {})}
            n_ep = int(imit.pop("episodes"))
            n_workers = int(imit.pop("workers"))
            t0 = time.perf_counter()
            data = collect_first_parallel(n_ep, cur.stage, stage_levels=stage_levels, redecide=redecide, seed=seed,
                                          workers=n_workers)
            t_collect = time.perf_counter() - t0
            stats = imitate(model, data, seed=seed, **imit)
            stats["collect_workers"] = n_workers
            stats["collect_seconds"] = t_collect
            stats["seconds"] = time.perf_counter() - t0
            meta_path = log.parent / "meta.json"
            meta = json.loads(meta_path.read_text())
            meta["imitation"] = stats
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
            print(f"[{run}] imitation: {stats['decisions']} decisions from {n_ep} episodes, "
                  f"accuracy(first) {stats['accuracy_first']:.4f}, {stats['seconds']:.0f} s", flush=True)
        elif kind == "map":
            pre = {**MAP_PRETRAIN, **(map_pretrain or {})}
            t0 = time.perf_counter()
            data = collect_map(int(pre["episodes"]), cur.stage, stage_levels=stage_levels, redecide=redecide,
                               seed=seed, predictor=predictor, sample_p=float(pre["sample_p"]),
                               workers=int(pre["workers"]))
            t_collect = time.perf_counter() - t0
            k, top = choose_k(data["scores"], data["valid"])
            model = make_map_model(venv, seed=seed, predictor=predictor, k=k, **model_overrides)
            stats = pretrain_value(model, data, epochs=int(pre["epochs"]), batch_size=int(pre["batch_size"]),
                                   learning_rate=float(pre["learning_rate"]), seed=seed)
            stats.update(k=k, k_target=K_TARGET, k_achieved_top_prob=top, episodes=int(pre["episodes"]),
                         sample_p=float(pre["sample_p"]), collect_workers=int(pre["workers"]),
                         real_decisions=int(len(data["scores"])),
                         mean_episode_return=float(np.mean(data["episode_returns"])),
                         collect_seconds=t_collect, seconds=time.perf_counter() - t0)
            extra_state["k"] = k
            meta_path = log.parent / "meta.json"
            meta = json.loads(meta_path.read_text())
            meta["map_pretrain"] = stats
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
            print(f"[{run}] map pretrain: {len(data['scores'])} decisions from {pre['episodes']} episodes, "
                  f"k {k:.3f} (top prob {top:.3f}), value mse {stats['value_mse']:.3f}, {stats['seconds']:.0f} s",
                  flush=True)
            del data
        else:
            model = (make_hl_model if kind == "hl" else make_model)(venv, seed=seed, **model_overrides)
        if kind == "map":
            _map_state(model, extra_state, log.parent / "meta.json")
        _save(model, run, 0, on_checkpoint, {**extra_state, "num_timesteps": 0, "stage_idx": cur.idx,
                                             "stages": list(stages), "window": [list(w) for w in cur.window],
                                             "episodes": 0, "elapsed": 0.0})
        cb = _TrainCallback(run, cur, total_steps, on_checkpoint, extra_state=extra_state,
                            resume_every=resume_every, on_resume_save=on_resume_save)
        if zero_only:
            venv.close()
            print(f"[{run}] stopped after the 0 % checkpoint (zero_only)", flush=True)
            return
    else:
        pct, st = found
        if tuple(st["stages"]) != stages:
            raise ValueError(f"checkpoint stages {st['stages']} differ from {list(stages)}")
        step = int(st["num_timesteps"])
        cur.idx = int(st["stage_idx"])
        cur.window.extend(tuple(w) for w in st["window"])
        venv = cls([_make_env(cur.stage, **env_kwargs) for _ in range(n_envs)])
        if cur.idx > 0:
            venv.env_method("set_stage", cur.stage, c.MIX_PREV)
        venv.seed(seed + step)
        latest = pct == "latest"
        src = resume_path(run) if latest else c.checkpoint_path(run, pct)
        model = MaskablePPO.load(str(src), env=venv, device="cpu")
        model.num_timesteps = step  # set by load as well; explicit for clarity
        if kind == "map":
            _map_state(model, extra_state)
            if (map_k is not None and float(map_k) != extra_state["k"]) or \
                    (unfreeze_predictor and not extra_state["unfreeze_predictor"]):
                raise ValueError(f"--resume with map_k={map_k} / unfreeze_predictor={unfreeze_predictor} differs from "
                                 f"the checkpoint (k {extra_state['k']}, unfrozen {extra_state['unfreeze_predictor']})")
        after_pct = int(st.get("last_pct", 0)) if latest else int(pct)
        meta = c.run_meta(**args, resumed_from_pct=None if latest else pct, resumed_from_step=step,
                          resumed_from="resume_latest" if latest else f"p{int(pct):03d}")
        tag = f"latest_{step}" if latest else f"p{int(pct):03d}"
        (log.parent / f"meta_resume_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2,
                                                                       default=str) + "\n")
        _truncate_log(log, step)
        cb = _TrainCallback(run, cur, total_steps, on_checkpoint, after_pct=after_pct, episodes=int(st["episodes"]),
                            elapsed=float(st["elapsed"]), extra_state=extra_state, resume_every=resume_every,
                            on_resume_save=on_resume_save, start_step=step)
        where = f"resume_latest (after {after_pct}%)" if latest else f"{pct}%"
        print(f"[{run}] resuming from {where} (step {step}, stage {cur.stage})", flush=True)
    cb.verbose = 1
    try:
        remaining = total_steps - model.num_timesteps
        if remaining > 0:
            model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=found is None)
        _save(model, run, 100, on_checkpoint, cb.state() if getattr(cb, "model", None) is not None else None)
    finally:
        venv.close()
    if cur.idx < len(stages) - 1:
        print(f"[{run}] finished on stage {cur.stage} without reaching stage {stages[-1]}", flush=True)


def _map_state(model, extra_state: dict, meta_path: Path | None = None) -> None:
    """Record the map policy's k and whether its predictor is trainable (state files, and meta.json if given)."""
    net = model.policy.mlp_extractor
    extra_state.update(k=float(net.k), unfreeze_predictor=bool(net.unfreeze))
    if meta_path is not None and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["map_policy"] = {"k": float(net.k), "unfreeze_predictor": bool(net.unfreeze),
                              "trainable_params": int(sum(p.numel() for p in model.policy.parameters()
                                                          if p.requires_grad)),
                              "learning_rate": float(model.lr_schedule(1)), "ent_coef": float(model.ent_coef),
                              "target_kl": model.target_kl}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")


def _resume_source(run: str):
    """("latest" | pct, state): resume_latest when it holds more steps than the newest pct checkpoint, else that."""
    found = _latest_checkpoint(run)
    rp = resume_path(run)
    if rp.exists() and rp.with_suffix(".json").exists() and (found is None or found[0] != 100):
        st = json.loads(rp.with_suffix(".json").read_text())
        if "num_timesteps" in st and (found is None or int(st["num_timesteps"]) > int(found[1]["num_timesteps"])):
            return "latest", st
    return found


def _latest_checkpoint(run: str):
    """(pct, state) of the latest checkpoint that has both the model and its state file, or None."""
    for pct in sorted(c.CHECKPOINT_PCTS, reverse=True):
        if c.checkpoint_path(run, pct).exists() and _state_path(run, pct).exists():
            st = json.loads(_state_path(run, pct).read_text())
            if "num_timesteps" in st:
                return pct, st
    return None


def _truncate_log(log: Path, step: int) -> None:
    """Drop rows written after `step` (they belong to the lost part of the run)."""
    if not log.exists():
        return
    with open(log, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["global_step"]) <= step]
    with open(log, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=c.TRAIN_LOG_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def load_policy(path, *, deterministic: bool = True, shield: bool = False) -> c.Policy:
    """policy(obs, mask, state) from a checkpoint; it applies the mask it is given.

    A selection model ((SEL_OBS_DIM,), 12c) comes back as select.SelectPolicy with the redecide rule stored next
    to the checkpoint (ckpt_pNNN.json) or in the run's meta.json; its return is ruled, so shield changes nothing.
    A high-level model (observation space (HL_OBS_DIM,)) comes back as macro.HLPolicy (shield=True filters its
    candidates for ppo+shield); a primitive model as a closure over model.predict (its shield lives in the env).
    deterministic=False samples the action instead (diagnostics only, scripts/eval_policy.py --stochastic; it draws
    from torch's global generator, which the caller seeds). Evaluation and verdicts always use the default."""
    torch.set_num_threads(1)  # evaluation runs one episode at a time; more threads only fight each other
    model = MaskablePPO.load(str(path), device="cpu")
    if isinstance(model.observation_space, spaces.Dict) and "patch" in model.observation_space.spaces:
        from .mapsel import MapSelectPolicy
        return MapSelectPolicy(model, deterministic=deterministic, redecide=_redecide_of(path))
    if tuple(model.observation_space.shape or ()) == (c.SEL_OBS_DIM,):
        from .select import SelectPolicy
        return SelectPolicy(model, deterministic=deterministic, redecide=_redecide_of(path))
    if tuple(model.observation_space.shape or ()) == (c.HL_OBS_DIM,):
        from .macro import HLPolicy
        return HLPolicy(model, deterministic=deterministic, shield=shield)

    def policy(obs, mask, state) -> int:
        action, _ = model.predict(obs, action_masks=np.asarray(mask, dtype=bool), deterministic=deterministic)
        return int(action)

    return policy


def _redecide_of(path) -> str:
    """The redecide rule of a selection checkpoint: its ckpt json, else the run's meta.json."""
    path = Path(path)
    for src in (path.with_suffix(".json"), c.train_log_path(path.parent.name).parent / "meta.json"):
        if src.exists():
            rule = json.loads(src.read_text()).get("redecide")
            if rule in c.SEL_REDECIDE:
                return rule
    raise ValueError(f"no redecide rule stored for {path}")
