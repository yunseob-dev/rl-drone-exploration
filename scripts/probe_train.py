"""Probe training runs (not a gate): knobs that leave the RL definition untouched.

Requested by drone-orch after ppo_smoke_16 settled into early landing (05-work-plan risk 4). Run names ppo_probe_*.
  --ent-coef X        entropy bonus passed to MaskablePPO (model_overrides)
  --stage-level K LO HI   battery level interval of stage K for this run only. contract.STAGES is not changed:
                      a StageSampler subclass with the same draw order replaces the sampler in this process
                      (DummyVecEnv only, so the replacement reaches every environment and env.set_stage).
What was changed is written into the run's meta.json ("probe").

    uv run python scripts/probe_train.py --run ppo_probe_ent_16 --total-steps 600000 --ent-coef 0.05 --git-push
    uv run python scripts/probe_train.py --run ppo_probe_bat_16 --total-steps 600000 --stage-level 1 3.0 3.0 --git-push
"""
from __future__ import annotations

import argparse

from drone_rl import contract as c
from drone_rl import env as env_mod
from drone_rl import ppo
from drone_rl.building import stage_building

from train_ppo import git_checkpoint

LEVELS: dict[int, tuple[float, float]] = {}


class ProbeSampler(env_mod.StageSampler):
    """StageSampler with the same draws (mix coin, seed, uniform level, battery) but per-run level intervals."""

    def __call__(self, rng):
        k = self.k
        if k > 1 and rng.random() < self.mix_prev:
            k -= 1
        seed = int(rng.integers(*c.TRAIN_SEED_RANGE))
        lo, hi = LEVELS.get(k, c.stage(k)["levels"])
        level = float(rng.uniform(lo, hi))
        building = stage_building(k, seed)
        return building, c.battery_for(building, level), k


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ent-coef", type=float)
    ap.add_argument("--stage-level", nargs=3, action="append", default=[], metavar=("K", "LO", "HI"))
    ap.add_argument("--git-push", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not args.run.startswith("ppo_probe_"):
        raise SystemExit("probe runs are named ppo_probe_*")
    probe = {}
    overrides = {}
    if args.ent_coef is not None:
        overrides["ent_coef"] = args.ent_coef
        probe["ent_coef"] = args.ent_coef
    for k, lo, hi in args.stage_level:
        LEVELS[int(k)] = (float(lo), float(hi))
    if LEVELS:
        probe["levels"] = {str(k): list(v) for k, v in LEVELS.items()}
        env_mod.StageSampler = ProbeSampler  # env.set_stage looks it up here
        ppo.StageSampler = ProbeSampler  # ppo._make_env looks it up here
    ppo.train(args.run, stages=tuple(args.stages), total_steps=args.total_steps, seed=args.seed, n_envs=4,
              vec_env="dummy", on_checkpoint=git_checkpoint if args.git_push else None, resume=args.resume,
              meta_extra={"probe": probe}, **overrides)


if __name__ == "__main__":
    main()
