"""Selection-only policy (decision 25, docs/dev/02-contracts.md section 12c).

The return is ruled, not learned: candidates are the frontier cells the drone can reach and come back from
(frontier.candidates(..., k=SEL_K, shield=True), ranked like gainlos), and the return action is legal only when
there is no candidate. The policy only chooses which candidate to fly to. The environment, the reward and the
records (primitive actions) are unchanged; MacroController(n_cand=SEL_K, redecide=...) turns choices into moves.

The network scores every candidate with the same weights (SelNet), so permuting the candidate slots permutes the
logits; the return logit is a constant that only the mask decides on.
SB3 and torch are imported here and in ppo.py only.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

from . import contract as c
from .env import DroneExploreEnv
from .frontier import candidates, sel_features, sel_mask
from .macro import MacroController
from .sensor import ray_table

__all__ = ["SelNet", "SelPolicyNet", "SelectEnv", "SelectPolicy", "sel_features", "sel_mask", "sel_observation"]

ENC = 64  # candidate encoding width (decision 25, 2.3)


def sel_candidates(state: c.ExploreState, table=None):
    return candidates(state, k=c.SEL_K, table=table, shield=True)


def sel_observation(cand, state: c.ExploreState, vec: np.ndarray) -> np.ndarray:
    """concat(sel_features(cand, state), vec): the (SEL_OBS_DIM,) observation of a decision."""
    return np.concatenate([sel_features(cand, state), np.asarray(vec, dtype=np.float32)]).astype(np.float32)


# --- Environment.

class SelectEnv(gym.Env):
    """DroneExploreEnv driven by candidate choices (12c). Arguments are DroneExploreEnv's plus redecide.

    step(a) starts the macro and runs primitive steps until a new decision is needed or the episode ends; the
    reward is the sum of the primitive rewards; info is the last primitive info plus "macro_len".
    """

    metadata = {"render_modes": []}

    def __init__(self, sampler=None, *, redecide: str = "A", **env_kwargs):
        super().__init__()
        self.base = DroneExploreEnv(sampler, **env_kwargs)
        self.table = self.base.table
        self.redecide = redecide
        self.macro = MacroController(n_cand=c.SEL_K, redecide=redecide)
        self.action_space = spaces.Discrete(c.SEL_N_ACTIONS)
        self.observation_space = spaces.Box(-np.inf, np.inf, (c.SEL_OBS_DIM,), np.float32)
        self.cand = None
        self._vec = None

    def set_stage(self, k: int, mix_prev: float = c.MIX_PREV) -> None:
        self.base.set_stage(k, mix_prev)

    def state(self) -> c.ExploreState:
        return self.base.state()

    def _decide_obs(self) -> np.ndarray:
        st = self.base.state()
        self.cand = sel_candidates(st, self.table)
        return sel_observation(self.cand, st, self._vec)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.base.reset(seed=seed, options=options)
        self.macro.reset()
        self._vec = obs["vec"]
        return self._decide_obs(), info

    def action_masks(self) -> np.ndarray:
        return sel_mask(self.cand)

    def step(self, action):
        a = int(action)
        if not (0 <= a < c.SEL_N_ACTIONS) or not self.action_masks()[a]:
            raise ValueError(f"selection action {a} is masked")
        self.macro.start(a, self.cand)
        total, n = 0.0, 0
        while True:
            obs, r, term, trunc, info = self.base.step(self.macro.next_action(self.base.state()))
            total += r
            n += 1
            self._vec = obs["vec"]
            if term or trunc or self.macro.needs_decision(self.base.state()):
                break
        info = {**info, "macro_len": n}
        return self._decide_obs(), total, term, trunc, info


# --- Network (decision 25, 2.3).

def _mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class SelNet(nn.Module):
    """Shared candidate scorer. forward(features) -> (logits (B, SEL_N_ACTIONS), value latent (B, ENC)).

    Encoder [cand 13, vec 8] -> 64 -> 64 (same weights for every slot); context = mean and max over the valid
    slots (128); score [encoding, context] -> 64 -> 1; value latent [context, vec] -> 64. The return logit is 0.
    """

    def __init__(self):
        super().__init__()
        self.latent_dim_pi = c.SEL_N_ACTIONS
        self.latent_dim_vf = ENC
        self.enc = _mlp([c.SEL_FEATS + c.VEC_DIM, ENC, ENC])
        self.score = nn.Sequential(nn.Linear(3 * ENC, ENC), nn.ReLU(), nn.Linear(ENC, 1))
        self.value = _mlp([2 * ENC + c.VEC_DIM, ENC])

    def _context(self, features: torch.Tensor):
        b = features.shape[0]
        cand = features[:, : c.SEL_K * c.SEL_FEATS].reshape(b, c.SEL_K, c.SEL_FEATS)
        vec = features[:, c.SEL_K * c.SEL_FEATS:]
        valid = (cand[:, :, 0] > 0.5).unsqueeze(-1).float()
        enc = self.enc(torch.cat([cand, vec.unsqueeze(1).expand(-1, c.SEL_K, -1)], dim=-1))
        n = valid.sum(dim=1).clamp(min=1.0)
        mean = (enc * valid).sum(dim=1) / n
        mx = torch.where(valid > 0, enc, torch.full_like(enc, -1e9)).max(dim=1).values
        mx = torch.where(valid.sum(dim=1) > 0, mx, torch.zeros_like(mx))
        return enc, torch.cat([mean, mx], dim=-1), vec

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        enc, ctx, _ = self._context(features)
        scores = self.score(torch.cat([enc, ctx.unsqueeze(1).expand(-1, c.SEL_K, -1)], dim=-1)).squeeze(-1)
        return torch.cat([scores, torch.zeros_like(scores[:, :1])], dim=1)  # return logit: constant

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        _, ctx, vec = self._context(features)
        return self.value(torch.cat([ctx, vec], dim=-1))

    def forward(self, features: torch.Tensor):
        return self.forward_actor(features), self.forward_critic(features)


class SelPolicyNet(MaskableActorCriticPolicy):
    """MaskableActorCriticPolicy whose actor logits come straight from SelNet (action_net is the identity)."""

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SelNet()

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


# --- Policy over primitive actions.

class SelectPolicy:
    """contract.Policy driven by a selection model (evaluation, records, scenes). Its return rate is 1 by design.

    The macro is cleared when state.steps == 0; the primitive mask is only used to check the chosen action.
    """

    needs_truth = False

    def __init__(self, model, *, deterministic: bool = True, redecide: str, sensor_radius: int | None = None):
        self.model = model
        self.deterministic = bool(deterministic)
        self.redecide = redecide
        self.table = ray_table(c.SENSOR_RADIUS if sensor_radius is None else int(sensor_radius))
        self.macro = MacroController(n_cand=c.SEL_K, redecide=redecide)

    def __call__(self, obs, mask, state: c.ExploreState) -> int:
        if state.steps == 0:
            self.macro.reset()
        if self.macro.needs_decision(state):
            cand = sel_candidates(state, self.table)
            a, _ = self.model.predict(sel_observation(cand, state, obs["vec"]), action_masks=sel_mask(cand),
                                      deterministic=self.deterministic)
            self.macro.start(int(a), cand)
        act = self.macro.next_action(state)
        if not mask[act]:
            raise RuntimeError(f"macro produced masked primitive action {act}")
        return int(act)
