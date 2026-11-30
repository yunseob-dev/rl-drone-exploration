#!/usr/bin/env bash
# 0-4 (docs/dev/05-work-plan.md): make the three dev worktrees. Run once from the main tree, on develop.
# Owner: the orchestrator session (drone-orch). Safe to run again: existing worktrees are left alone.
# SKIP_SYNC=1 skips "uv sync && uv run pytest -q" inside each worktree.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [ "$(git branch --show-current)" != "develop" ]; then
  echo "develop 브랜치의 본 작업 트리에서 실행한다" >&2
  exit 1
fi
git pull --ff-only origin develop
for pair in dev1:feat/env-train dev2:feat/baseline-eval dev3:feat/viz; do
  name=${pair%%:*}
  branch=${pair#*:}
  if [ -d ".worktrees/$name" ]; then
    echo "이미 있음: .worktrees/$name"
    continue
  fi
  if git show-ref --verify --quiet "refs/heads/$branch"; then
    git worktree add ".worktrees/$name" "$branch"
  else
    git worktree add ".worktrees/$name" -b "$branch" develop
  fi
  if [ "${SKIP_SYNC:-0}" != "1" ]; then
    (cd ".worktrees/$name" && uv sync && uv run pytest -q)
  fi
done
git worktree list
