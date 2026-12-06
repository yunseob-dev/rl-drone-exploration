"""Run one episode with any policy. Owned by the orchestrator session (drone-orch).

The environment is passed in, so this module imports neither the environment nor any learning library.
Contract: docs/dev/02-contracts.md, section 9.
"""
from __future__ import annotations

import time

import numpy as np

from .contract import A_LAND, Building, EpisodeRecord, EpisodeTrace, Policy


def run_episode(env, policy: Policy, building: Building, battery: int) -> EpisodeTrace:
    """Roll `policy` on `building` with `battery` moves until the episode ends."""
    if getattr(policy, "needs_truth", False):
        policy.begin(building)  # only a map-aware policy ever receives the true building
    obs, info = env.reset(options={"building": building, "battery": int(battery)})
    cells = [env.state().pos]
    coverage, left, home = [float(info["coverage"])], [int(info["battery"])], [int(info["dist_home"])]
    actions: list[int] = []
    rewards: list[float] = []
    decide = 0.0
    while True:
        mask = env.action_masks()
        state = env.state()
        t0 = time.perf_counter()
        action = int(policy(obs, mask, state))
        decide += time.perf_counter() - t0
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        rewards.append(float(reward))
        if action != A_LAND:
            cells.append(env.state().pos)
            coverage.append(float(info["coverage"]))
            left.append(int(info["battery"]))
            home.append(int(info["dist_home"]))
        if terminated or truncated:
            break
    return EpisodeTrace(
        building=building, battery0=int(battery), actions=actions, cells=cells, rewards=rewards,
        coverage=coverage, battery=left, dist_home=home, reveal_step=env.state().reveal_step.copy(),
        success=bool(info["success"]), fail_reason=info["fail_reason"], decide_ms=decide * 1000.0,
    )


def replay(env, building: Building, battery: int, actions, *, expect: EpisodeRecord | None = None) -> EpisodeTrace:
    """Roll recorded actions again. Raises ValueError when they do not make exactly one whole episode, or when
    `expect` is given and the episode's success, fail_reason, steps or final coverage differ from that record
    (a changed environment or generator)."""
    todo = [int(a) for a in actions]
    it = iter(todo)

    def recorded(obs, mask, state) -> int:
        try:
            return next(it)
        except StopIteration:
            raise ValueError("recorded actions ended before the episode did") from None

    trace = run_episode(env, recorded, building, battery)
    if len(trace.actions) != len(todo):
        raise ValueError(f"the episode ended after {len(trace.actions)} of {len(todo)} recorded actions")
    if expect is not None:
        got = (trace.success, trace.fail_reason, len(trace.cells) - 1)
        want = (expect.success, expect.fail_reason, expect.steps)
        if got != want or abs(trace.coverage[-1] - expect.coverage) > 1e-9:
            raise ValueError(f"replay differs from the record: success, fail_reason, steps {got} vs {want}, "
                             f"coverage {trace.coverage[-1]!r} vs {expect.coverage!r}")
    return trace


def random_policy(seed: int) -> Policy:
    """Uniform over the legal actions; all of its randomness comes from `seed`. For tests only.

    This is NOT the evaluated baseline "random" (docs/dev/02-contracts.md, section 10): that one keeps the
    common return rule and always comes back; make_policy("random") builds it, not this function.
    """
    rng = np.random.default_rng(seed)

    def policy(obs, mask, state) -> int:
        return int(rng.choice(np.flatnonzero(mask)))

    return policy
