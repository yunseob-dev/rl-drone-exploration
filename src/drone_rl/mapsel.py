"""Map-patch selection policy (decision 26, docs/dev/02-contracts.md section 12d).

12c (16 shielded candidates, ruled return, re-decision rule B) plus, for every candidate, the drone's map cut around
it (13 x 13, all levels) and a frozen gain predictor (EXP-06 "patch"). Candidate logits are
    k * (predicted gain / P) / max_j(predicted gain / P) + residual,
the residual's last layer starts at zero, so the 0 % checkpoint's deterministic choice is pred_patch's. PPO learns
the residual and the value; the predictor's weights stay fixed. The return logit is a constant (the mask decides).

The patches and the predictor come from gainpred.py (dev2) when it is merged; until then stand-ins written to the
12d signatures (and to scripts/exp06_gain_pred.py, whose patch.pt they load) are used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from . import contract as c
from .core import repo_root
from .macro import MacroController
from .select import SelectEnv, sel_candidates, sel_mask, sel_observation
from .sensor import ray_table

__all__ = ["MapNet", "MapPolicyNet", "MapSelectEnv", "MapSelectPolicy", "map_observation", "pred_choice"]

PATCH_SIDE = 13
ENC = 128  # the predictor head's hidden width (its candidate encoding)
RES = 64  # residual / value hidden width


# --- Patches and predictor: dev2's gainpred.py when available, else stand-ins to the 12d signatures.

try:  # pragma: no cover - depends on dev2's merge
    from .gainpred import PATCH_R, PatchPredictor, cand_patches, load_predictor, patch_at  # type: ignore
except ImportError:  # pragma: no cover
    PATCH_R = 6

    def patch_at(known: np.ndarray, cell) -> np.ndarray:
        """(HEIGHT_MAX, 13, 13) codes around `cell`; outside the building and missing levels are K_BLOCKED."""
        d = known.shape[0]
        pk = np.pad(known, ((0, c.HEIGHT_MAX - d), (PATCH_R, PATCH_R), (PATCH_R, PATCH_R)),
                    constant_values=c.K_BLOCKED)
        _, y, x = (int(v) for v in cell)
        return pk[:, y:y + 2 * PATCH_R + 1, x:x + 2 * PATCH_R + 1]

    def cand_patches(state: c.ExploreState, cand) -> np.ndarray:
        out = np.zeros((c.SEL_K, c.HEIGHT_MAX, PATCH_SIDE, PATCH_SIDE), dtype=np.uint8)
        if len(cand.cells):
            d = state.known.shape[0]
            pk = np.pad(state.known, ((0, c.HEIGHT_MAX - d), (PATCH_R, PATCH_R), (PATCH_R, PATCH_R)),
                        constant_values=c.K_BLOCKED)
            for i, (_, y, x) in enumerate(np.asarray(cand.cells, dtype=int)):
                out[i] = pk[:, y:y + 2 * PATCH_R + 1, x:x + 2 * PATCH_R + 1]
        return out

    class PatchPredictor(nn.Module):
        """EXP-06 "patch": conv over the one-hot patch, then [conv, feats21] -> 128 -> 128 -> gain / 100."""

        def __init__(self, in_feats: int = c.SEL_FEATS + c.VEC_DIM, levels: int = c.HEIGHT_MAX, ch: int = 32,
                     hidden: int = ENC):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(3 * levels, ch, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(),
                                      nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(ch * 16 + in_feats, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                      nn.ReLU(), nn.Linear(hidden, 1))

        def forward(self, x, patch):
            return self.head(torch.cat([self.conv(patch), x], dim=1)).squeeze(-1)

    def load_predictor(path) -> PatchPredictor:
        ck = torch.load(Path(path), weights_only=True)
        model = PatchPredictor(ck["in_feats"], ck["levels"])
        model.load_state_dict(ck["state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model


def _one_hot(patch_codes: torch.Tensor) -> torch.Tensor:
    """(N, D, 13, 13) codes 0/1/2 (any dtype) -> (N, 3 * D, 13, 13) float, channel 3 * z + code."""
    t = patch_codes.round().long().clamp(0, 2)
    oh = nn.functional.one_hot(t, 3).permute(0, 1, 4, 2, 3)
    return oh.reshape(t.shape[0], -1, t.shape[2], t.shape[3]).float()


def _predict(predictor, feats21: torch.Tensor, patch_codes: torch.Tensor):
    """(gain (N,), encoding (N, ENC)): the predictor's output in cells and its last hidden layer."""
    h = torch.cat([predictor.conv(_one_hot(patch_codes)), feats21], dim=1)
    enc = predictor.head[:-1](h)
    return predictor.head[-1](enc).squeeze(-1) * 100.0, enc


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def _parts(predictor, features: torch.Tensor):
    """(score = ratio / max ratio (B, SEL_K), encodings (B, SEL_K, ENC), context (B, 2 ENC), vec (B, VEC_DIM))."""
    b = features.shape[0]
    feat = features[:, : c.SEL_OBS_DIM]
    cand = feat[:, : c.SEL_K * c.SEL_FEATS].reshape(b, c.SEL_K, c.SEL_FEATS)
    vec = feat[:, c.SEL_K * c.SEL_FEATS:]
    patch = features[:, c.SEL_OBS_DIM:].reshape(b * c.SEL_K, c.HEIGHT_MAX, PATCH_SIDE, PATCH_SIDE)
    valid = cand[:, :, 0] > 0.5
    x21 = torch.cat([cand, vec.unsqueeze(1).expand(-1, c.SEL_K, -1)], dim=-1).reshape(b * c.SEL_K, -1)
    with torch.no_grad():
        gain, enc = _predict(predictor, x21, patch)
    gain, enc = gain.reshape(b, c.SEL_K), enc.reshape(b, c.SEL_K, ENC)
    p = (cand[:, :, 1] * c.BATTERY_NORM).clamp(min=1.0)
    ratio = gain.clamp(min=1e-3) / p
    ratio = torch.where(valid, ratio, torch.zeros_like(ratio))
    top = ratio.max(dim=1, keepdim=True).values.clamp(min=1e-9)
    vf = valid.unsqueeze(-1).float()
    n = vf.sum(dim=1).clamp(min=1.0)
    mean = (enc * vf).sum(dim=1) / n
    mx = torch.where(vf > 0, enc, torch.full_like(enc, -1e9)).max(dim=1).values
    mx = torch.where(vf.sum(dim=1) > 0, mx, torch.zeros_like(mx))
    ctx = torch.cat([mean, mx], dim=-1)
    return ratio / top, enc, ctx, vec


# --- Environment.

def map_observation(cand, state: c.ExploreState, vec) -> dict:
    return {"feat": sel_observation(cand, state, vec), "patch": cand_patches(state, cand)}


class MapSelectEnv(SelectEnv):
    """SelectEnv with the observation {"feat": (SEL_OBS_DIM,), "patch": (SEL_K, HEIGHT_MAX, 13, 13) uint8}."""

    def __init__(self, sampler=None, *, redecide: str = "B", **env_kwargs):
        super().__init__(sampler, redecide=redecide, **env_kwargs)
        self.observation_space = spaces.Dict({
            "feat": spaces.Box(-np.inf, np.inf, (c.SEL_OBS_DIM,), np.float32),
            "patch": spaces.Box(0, 2, (c.SEL_K, c.HEIGHT_MAX, PATCH_SIDE, PATCH_SIDE), np.uint8),
        })

    def _decide_obs(self):
        st = self.base.state()
        self.cand = sel_candidates(st, self.table)
        return map_observation(self.cand, st, self._vec)


# --- Network.

class _PassThrough(BaseFeaturesExtractor):
    """Concatenates feat and the flattened patch codes; MapNet splits them again."""

    def __init__(self, observation_space: spaces.Dict):
        n = c.SEL_OBS_DIM + int(np.prod(observation_space["patch"].shape))
        super().__init__(observation_space, n)

    def forward(self, obs):
        return torch.cat([obs["feat"].float(), obs["patch"].float().flatten(1)], dim=1)


class MapNet(nn.Module):
    """forward(features) -> (logits (B, SEL_N_ACTIONS), value latent (B, RES)); decision 26, 2.3."""

    def __init__(self, predictor_path: str, k: float):
        super().__init__()
        self.latent_dim_pi = c.SEL_N_ACTIONS
        self.latent_dim_vf = RES
        self.k = float(k)
        self.predictor = load_predictor(resolve(predictor_path))
        self.residual = nn.Sequential(nn.Linear(3 * ENC + c.VEC_DIM, RES), nn.ReLU(), nn.Linear(RES, 1))
        self.value = nn.Sequential(nn.Linear(2 * ENC + c.VEC_DIM, RES), nn.ReLU())
        self.zero_residual()

    def zero_residual(self) -> None:
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.predictor.eval()  # frozen, always in eval mode
        return self

    def _parts(self, features: torch.Tensor):
        return _parts(self.predictor, features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        score, enc, ctx, vec = self._parts(features)
        res_in = torch.cat([enc, ctx.unsqueeze(1).expand(-1, c.SEL_K, -1),
                            vec.unsqueeze(1).expand(-1, c.SEL_K, -1)], dim=-1)
        logits = self.k * score + self.residual(res_in).squeeze(-1)
        return torch.cat([logits, torch.zeros_like(logits[:, :1])], dim=1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        _, _, ctx, vec = self._parts(features)
        return self.value(torch.cat([ctx, vec], dim=-1))

    def forward(self, features: torch.Tensor):
        return self.forward_actor(features), self.forward_critic(features)


class MapPolicyNet(MaskableActorCriticPolicy):
    """Policy over MapNet. policy_kwargs: predictor_path, k. ortho_init is off (it would overwrite the predictor)."""

    def __init__(self, *args, predictor_path: str, k: float, **kwargs):
        self._predictor_path, self._k = predictor_path, float(k)
        kwargs["ortho_init"] = False
        kwargs["features_extractor_class"] = _PassThrough
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = MapNet(self._predictor_path, self._k)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad], lr=lr_schedule(1),
                                              **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> dict:
        data = super()._get_constructor_parameters()
        data.update(predictor_path=self._predictor_path, k=self._k)
        data.pop("ortho_init", None)
        data.pop("features_extractor_class", None)
        return data


# --- The 0 % rule (value pretraining and the agreement check) and the policy over primitive actions.

def pred_choice(predictor, obs: dict) -> tuple[int, bool]:
    """(slot, tied) of the largest predicted gain / P among the valid candidates: the 0 % checkpoint's
    deterministic choice (argmax, first slot on ties); tied says whether another slot had the same score.
    SEL_A_RETURN when there is no candidate."""
    valid = obs["feat"][: c.SEL_K * c.SEL_FEATS].reshape(c.SEL_K, c.SEL_FEATS)[:, 0] > 0.5
    if not valid.any():
        return c.SEL_A_RETURN, False
    features = torch.cat([torch.as_tensor(obs["feat"], dtype=torch.float32)[None],
                          torch.as_tensor(obs["patch"])[None].float().flatten(1)], dim=1)
    with torch.no_grad():
        score = _parts(predictor, features)[0][0].numpy()
    s = np.where(valid, score, -np.inf)
    best = int(np.argmax(s))
    return best, bool((s == s[best]).sum() > 1)


class MapSelectPolicy:
    """contract.Policy driven by a map-patch model. The return is ruled (rate 1 by design)."""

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
            a, _ = self.model.predict(map_observation(cand, state, obs["vec"]), action_masks=sel_mask(cand),
                                      deterministic=self.deterministic)
            self.macro.start(int(a), cand)
        act = self.macro.next_action(state)
        if not mask[act]:
            raise RuntimeError(f"macro produced masked primitive action {act}")
        return int(act)
