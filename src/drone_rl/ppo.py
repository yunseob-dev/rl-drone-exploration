"""MaskablePPO training with a curriculum, and loading a trained policy. SB3 and torch are imported only here.

Contract: docs/dev/02-contracts.md, section 12; flows 10 and 11 of docs/dev/03-flows.md.
"""
from __future__ import annotations

import csv
import json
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
                 after_pct: int = 0, episodes: int = 0, elapsed: float = 0.0):
        super().__init__()
        self.run, self.cur, self.total = run, curriculum, total_steps
        self.on_checkpoint = on_checkpoint
        self.pending = [p for p in c.CHECKPOINT_PCTS if after_pct < p < 100]
        self.episodes = episodes
        self.elapsed0 = elapsed  # seconds already spent before a resume
        self.t0 = time.perf_counter()
        self.log_path = c.train_log_path(run)

    def elapsed(self) -> float:
        return self.elapsed0 + time.perf_counter() - self.t0

    def state(self) -> dict:
        """What --resume needs besides the model: curriculum, episode count, time spent."""
        return {"num_timesteps": int(self.num_timesteps), "stage_idx": self.cur.idx, "stages": list(self.cur.stages),
                "window": [list(w) for w in self.cur.window], "episodes": self.episodes, "elapsed": self.elapsed()}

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
            _save(self.model, self.run, pct, self.on_checkpoint, self.state())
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


def _save(model, run: str, pct: int, on_checkpoint=None, state: dict | None = None) -> Path:
    """Save the model and, next to it (ckpt_pNNN.json), the training state that --resume reads."""
    path = c.checkpoint_path(run, pct)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    _state_path(run, pct).write_text(json.dumps(state or {}, indent=1) + "\n")
    if on_checkpoint is not None:
        on_checkpoint(run, pct, path)
    return path


def _make_env(k: int, kind: str = "cnn", **env_kwargs) -> Callable:
    def thunk():
        sampler = StageSampler(k, levels=env_kwargs.get("stage_levels"))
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


def train(run: str, *, stages=(1, 2, 3, 4), total_steps: int, seed: int = 0, n_envs: int = 4,
          vec_env: str = "dummy", on_checkpoint=None, resume: bool = False, meta_extra: dict | None = None,
          landing_bonus: float = 0.0, outage_keep: float = 0.0, init_from: str | None = None,
          kind: str = "cnn", stage_levels: dict | None = None, **model_overrides) -> None:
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
    resume=True continues from the latest checkpoint of `run` (model, curriculum stage and window, episode count);
    rows of train.csv written after that checkpoint are dropped. The environments are reseeded with
    seed + checkpoint step, so a resumed run is reproducible but not identical to an uninterrupted one.
    """
    torch.set_num_threads(TORCH_THREADS)
    stages = tuple(int(k) for k in stages)
    cls = {"dummy": DummyVecEnv, "subproc": SubprocVecEnv}[vec_env]
    log = c.train_log_path(run)
    log.parent.mkdir(parents=True, exist_ok=True)
    args = dict(run=run, stages=list(stages), total_steps=total_steps, seed=seed, n_envs=n_envs, vec_env=vec_env,
                torch_threads=TORCH_THREADS,
                kind=kind,
                settings={**(dict(HL_SETTINGS, net_arch=HL_NET_ARCH) if kind == "hl" else
                             dict(gamma=GAMMA, n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
                                  ent_coef=ENT_COEF)), **model_overrides},
                landing_bonus=landing_bonus, outage_keep=outage_keep, init_from=init_from,
                stage_levels={str(k): list(v) for k, v in (stage_levels or {}).items()} or None,
                **(meta_extra or {}))
    if kind not in ("cnn", "hl"):
        raise ValueError(f"kind must be 'cnn' or 'hl', got {kind!r}")
    env_kwargs = dict(kind=kind, landing_bonus=landing_bonus, outage_keep=outage_keep, stage_levels=stage_levels)
    found = _latest_checkpoint(run) if resume else None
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
            print(f"[{run}] initialised from {init_from} (stage {cur.stage}, window {len(cur.window)})", flush=True)
        else:
            model = (make_hl_model if kind == "hl" else make_model)(venv, seed=seed, **model_overrides)
        _save(model, run, 0, on_checkpoint, {"num_timesteps": 0, "stage_idx": cur.idx, "stages": list(stages),
                                             "window": [list(w) for w in cur.window], "episodes": 0,
                                             "elapsed": 0.0})
        cb = _TrainCallback(run, cur, total_steps, on_checkpoint)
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
        model = MaskablePPO.load(str(c.checkpoint_path(run, pct)), env=venv, device="cpu")
        model.num_timesteps = step  # set by load as well; explicit for clarity
        meta = c.run_meta(**args, resumed_from_pct=pct, resumed_from_step=step)
        (log.parent / f"meta_resume_p{pct:03d}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2,
                                                                            default=str) + "\n")
        _truncate_log(log, step)
        cb = _TrainCallback(run, cur, total_steps, on_checkpoint, after_pct=pct, episodes=int(st["episodes"]),
                            elapsed=float(st["elapsed"]))
        print(f"[{run}] resuming from {pct}% (step {step}, stage {cur.stage})", flush=True)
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

    A high-level model (observation space (HL_OBS_DIM,)) comes back as macro.HLPolicy (shield=True filters its
    candidates for ppo+shield); a primitive model as a closure over model.predict (its shield lives in the env).
    deterministic=False samples the action instead (diagnostics only, scripts/eval_policy.py --stochastic; it draws
    from torch's global generator, which the caller seeds). Evaluation and verdicts always use the default."""
    torch.set_num_threads(1)  # evaluation runs one episode at a time; more threads only fight each other
    model = MaskablePPO.load(str(path), device="cpu")
    if tuple(model.observation_space.shape or ()) == (c.HL_OBS_DIM,):
        from .macro import HLPolicy
        return HLPolicy(model, deterministic=deterministic, shield=shield)

    def policy(obs, mask, state) -> int:
        action, _ = model.predict(obs, action_masks=np.asarray(mask, dtype=bool), deterministic=deterministic)
        return int(action)

    return policy
