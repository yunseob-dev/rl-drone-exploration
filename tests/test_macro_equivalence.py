"""Same-episode test of the high-level actions (docs/dev/02-contracts.md, section 12b; dev3).

For the same building, battery and model, the primitive actions DroneExploreEnv receives while HighLevelEnv is
rolled must equal the actions of rollout.run_episode(DroneExploreEnv(), HLPolicy(model), ...), and so must
success and final coverage. The model is a small, randomly initialised MLP (MaskablePPO); 20 building seeds
from the training range.

The primitive actions inside HighLevelEnv are collected by wrapping DroneExploreEnv.step (monkeypatch), so the
test does not depend on how HighLevelEnv stores its inner environment.
"""
import numpy as np
import pytest

from drone_rl import contract as c

macro = pytest.importorskip("drone_rl.macro")
pytest.importorskip("sb3_contrib")

from drone_rl.env import DroneExploreEnv  # noqa: E402
from drone_rl.evaluate import parse_battery, parse_building_spec  # noqa: E402
from drone_rl.rollout import run_episode  # noqa: E402

SEEDS = tuple(range(100, 120))  # training range (04-test-plan.md: generator tests use fixed training seeds)
STAGE = 2
BATTERY = "L0.5"


@pytest.fixture(scope="module")
def model():
    import torch
    from sb3_contrib import MaskablePPO

    torch.set_num_threads(1)
    env = macro.HighLevelEnv()
    return MaskablePPO("MlpPolicy", env, seed=0, n_steps=64, batch_size=32,
                       policy_kwargs={"net_arch": [32, 32]}, device="cpu")


def _high_level_actions(model, building, battery, monkeypatch):
    """Roll HighLevelEnv with the model; return the primitive actions DroneExploreEnv.step received and the
    last info."""
    seen: list[int] = []
    original = DroneExploreEnv.step

    def logged(self, action):
        seen.append(int(action))
        return original(self, action)

    monkeypatch.setattr(DroneExploreEnv, "step", logged)
    try:
        env = macro.HighLevelEnv()
        obs, info = env.reset(options={"building": building, "battery": int(battery)})
        done = False
        while not done:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
    finally:
        monkeypatch.setattr(DroneExploreEnv, "step", original)
    return seen, info


@pytest.mark.parametrize("seed", SEEDS)
def test_high_level_env_and_hl_policy_make_the_same_episode(model, seed, monkeypatch):
    building = parse_building_spec(f"stage{STAGE}:{seed}")
    battery, _ = parse_battery(BATTERY, building)

    hl_actions, info = _high_level_actions(model, building, battery, monkeypatch)
    trace = run_episode(DroneExploreEnv(), macro.HLPolicy(model), building, battery)

    assert trace.actions == hl_actions
    assert trace.success == bool(info["success"])
    assert trace.coverage[-1] == pytest.approx(float(info["coverage"]), abs=1e-12)
    assert all(0 <= a < c.N_ACTIONS for a in trace.actions)


def test_hl_policy_forgets_between_episodes(model):
    """HLPolicy carries nothing from one episode to the next: rolling A, B, A gives A twice the same."""
    env, pol = DroneExploreEnv(), macro.HLPolicy(model)
    a, b = (parse_building_spec(f"stage{STAGE}:{s}") for s in SEEDS[:2])
    first = run_episode(env, pol, a, parse_battery(BATTERY, a)[0])
    run_episode(env, pol, b, parse_battery(BATTERY, b)[0])
    again = run_episode(env, pol, a, parse_battery(BATTERY, a)[0])
    assert first.actions == again.actions
    assert np.isclose(first.coverage[-1], again.coverage[-1])
