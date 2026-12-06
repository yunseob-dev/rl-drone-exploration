"""Train MaskablePPO with the curriculum (docs/dev/02-contracts.md, section 12).

    uv run python scripts/train_ppo.py --run ppo_smoke_16 --stages 1 2 --total-steps 300000 --git-push

With --git-push every checkpoint is committed with the training log and meta.json and pushed to the current
branch (docs/dev/00-rules.md, "산출물"), so a reclaimed container loses at most one checkpoint interval.
After a reclaim, run the same command with --resume: training continues from the latest checkpoint.
"""
from __future__ import annotations

import argparse
import subprocess
import time

from drone_rl import contract as c
from drone_rl.core import repo_root
from drone_rl.ppo import train


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True)


def git_checkpoint(run: str, pct: int, path) -> None:
    """Commit the checkpoint, train.csv and meta.json of `run`, then push the current branch (4 tries)."""
    ck = c.checkpoint_path(run, pct)
    _git("add", str(ck), str(ck.with_suffix(".json")), str(c.train_log_path(run).parent))
    res = _git("commit", "-m", f"chore: {run} 체크포인트 {pct}%와 학습 기록을 남긴다")
    if res.returncode != 0:
        print(f"[git] nothing committed for {run} {pct}%: {res.stdout.strip()} {res.stderr.strip()}", flush=True)
        return
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    for i in range(4):
        res = _git("push", "-u", "origin", branch)
        if res.returncode == 0:
            print(f"[git] pushed {run} {pct}%", flush=True)
            return
        time.sleep(2 ** (i + 1))
    print(f"[git] push failed for {run} {pct}%: {res.stderr.strip()}", flush=True)


def _parse_levels(specs) -> dict | None:
    out = {}
    for spec in specs:
        k, lo, hi = spec.split(":")
        out[int(k)] = (float(lo), float(hi))
    return out or None


def _push(run: str, what: str) -> None:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    for i in range(4):
        res = _git("push", "-u", "origin", branch)
        if res.returncode == 0:
            print(f"[git] pushed {run} {what}", flush=True)
            return
        time.sleep(2 ** (i + 1))
    print(f"[git] push failed for {run} {what}: {res.stderr.strip()}", flush=True)


def git_resume(run: str, path) -> None:
    """Commit resume_latest.{zip,json}, train.csv and meta of `run` (resume-only checkpoint), then push."""
    from pathlib import Path

    path = Path(path)
    _git("add", str(path), str(path.with_suffix(".json")), str(c.train_log_path(run).parent))
    st = path.with_suffix(".json").read_text()
    step = __import__("json").loads(st).get("num_timesteps")
    res = _git("commit", "-m", f"chore: {run} 이어 돌리기용 중간 저장(step {step})을 남긴다")
    if res.returncode != 0:
        print(f"[git] nothing committed for {run} resume_latest: {res.stdout.strip()} {res.stderr.strip()}", flush=True)
        return
    _push(run, f"resume_latest (step {step})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="ppo_<description>_<size>")
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--vec-env", choices=("dummy", "subproc"), default="dummy")
    ap.add_argument("--git-push", action="store_true", help="commit and push every checkpoint")
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint of --run")
    ap.add_argument("--ent-coef", type=float, help="entropy bonus (default: ppo.ENT_COEF); recorded in meta.json")
    ap.add_argument("--learning-rate", type=float, help="PPO learning rate (default: the kind's settings)")
    ap.add_argument("--target-kl", type=float, help="PPO target_kl (default: the kind's settings)")
    ap.add_argument("--map-k", type=float, help="kind map with --init-from only: replace k in the new run (EXP-08)")
    ap.add_argument("--unfreeze-predictor", action="store_true",
                    help="kind map with --init-from only: train the gain predictor's weights too (EXP-08)")
    ap.add_argument("--landing-bonus", type=float, default=0.0, help="training-only reward variant (decision 22)")
    ap.add_argument("--outage-keep", type=float, default=0.0, help="training-only reward variant (decision 22)")
    ap.add_argument("--init-from", help="<run>:<pct>: start from that checkpoint's model, stage and window")
    ap.add_argument("--kind", choices=("cnn", "hl", "sel", "map"), default="cnn",
                    help="primitive CNN, high-level (12b), selection-only (12c) or map-patch policy (12d)")
    ap.add_argument("--redecide", choices=("A", "B"), default="A", help="kind sel only: re-decision rule (12c)")
    ap.add_argument("--predictor", help="kind map only: path of the gain predictor (12d)")
    ap.add_argument("--map-workers", type=int, default=1, help="kind map only: processes collecting 0 %% episodes")
    ap.add_argument("--zero-only", action="store_true", help="kind map only: stop after the 0 %% checkpoint")
    ap.add_argument("--imitation-workers", type=int, default=1,
                    help="kind sel only: processes collecting the imitation episodes (1 = one process)")
    ap.add_argument("--resume-every", type=int, default=None, metavar="N",
                    help="overwrite checkpoints/<run>/resume_latest every N steps (resume only; with --git-push, "
                         "committed and pushed each time)")
    ap.add_argument("--stage-levels", nargs="+", default=[], metavar="K:LO:HI",
                    help="override stage K's battery interval for this run only (EXP-04), e.g. 2:0.125:0.75")
    args = ap.parse_args()
    train(args.run, stages=tuple(args.stages), total_steps=args.total_steps, seed=args.seed, n_envs=args.n_envs,
          vec_env=args.vec_env, on_checkpoint=git_checkpoint if args.git_push else None, resume=args.resume,
          landing_bonus=args.landing_bonus, outage_keep=args.outage_keep, init_from=args.init_from, kind=args.kind,
          stage_levels=_parse_levels(args.stage_levels), redecide=args.redecide,
          imitation={"workers": args.imitation_workers}, predictor=args.predictor,
          map_pretrain={"workers": args.map_workers}, zero_only=args.zero_only, resume_every=args.resume_every,
          on_resume_save=git_resume if args.git_push and args.resume_every else None,
          map_k=args.map_k, unfreeze_predictor=args.unfreeze_predictor,
          **{key: val for key, val in (("ent_coef", args.ent_coef), ("learning_rate", args.learning_rate),
                                       ("target_kl", args.target_kl)) if val is not None})


if __name__ == "__main__":
    main()
