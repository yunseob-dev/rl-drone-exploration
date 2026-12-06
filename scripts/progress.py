"""Progress report for the orchestrator session (drone-orch). Read-only: never writes, never changes git state.

Rules: docs/dev/00-rules.md, "진행률 측정".
  code      develop has it and its test       100%
            the session branch has both          60%   (origin/<branch> if fetched, else the local branch)
            the branch has it without a test     30%
  measure   result files present in exp_dir(name) / expected files
  training  per stage: best return_rate in a training log / PROMOTE_RETURN_RATE (capped at 100%)
  eval      buildings per evaluation record
  scenes    gif / png / mp4 files per scene folder (scene* and graphs; dev3_check is not counted)

Run from the repository root: git fetch origin && uv run python scripts/progress.py
"""
from __future__ import annotations

import csv
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from drone_rl import contract as c

SESSIONS = {"dev1": "feat/env-train", "dev2": "feat/baseline-eval", "dev3": "feat/viz"}


@dataclass(frozen=True)
class Item:
    session: str
    path: str  # repo-relative file
    test: str | None  # repo-relative test file, None for scripts
    marker: str | None = None  # text that must be in the file (for a function added to an existing file)


ITEMS = [
    Item("dev1", "src/drone_rl/sensor.py", "tests/test_sensor.py"),
    Item("dev1", "src/drone_rl/homing.py", "tests/test_homing.py"),
    Item("dev1", "src/drone_rl/env.py", "tests/test_env.py"),
    Item("dev1", "src/drone_rl/mapgen.py", "tests/test_mapgen.py", "def generate_with_doors"),
    Item("dev1", "src/drone_rl/building.py", "tests/test_building.py"),
    Item("dev1", "src/drone_rl/ppo.py", "tests/test_ppo.py"),
    Item("dev1", "src/drone_rl/macro.py", "tests/test_macro.py"),
    Item("dev1", "scripts/measure_env.py", None),
    Item("dev1", "scripts/train_ppo.py", None),
    Item("dev2", "src/drone_rl/frontier.py", "tests/test_frontier.py"),
    Item("dev2", "src/drone_rl/frontier.py", "tests/test_frontier.py", "def candidates"),
    Item("dev2", "src/drone_rl/evaluate.py", "tests/test_evaluate.py"),
    Item("dev2", "scripts/eval_policy.py", None),
    Item("dev2", "scripts/eval_summary.py", None),
    Item("dev2", "scripts/measure_headroom.py", None),
    Item("dev2", "scripts/verdict.py", None),
    Item("dev3", "src/drone_rl/render.py", "tests/test_render.py"),
    Item("dev3", "src/drone_rl/record.py", "tests/test_record.py"),
    Item("dev3", "src/drone_rl/plots.py", "tests/test_plots.py"),
    Item("dev3", "src/drone_rl/viewer.py", "tests/test_viewer.py"),
    Item("dev3", "tests/test_macro_equivalence.py", None),
    Item("dev3", "scripts/viewer.py", None),
    Item("dev3", "scripts/scene_graphs.py", None),
] + [Item("dev3", f"scripts/scene{k}_{n}.py", None) for k, n in enumerate(
    ["intro", "frontier", "training", "curriculum", "side_by_side", "turn_back", "failures", "altitude"], start=1)]

EXPECTED = {  # experiment design documents, section 9
    "exp01_env-speed-and-3d-check": ("speed.csv", "visibility.csv"),
    "exp02_baseline-headroom": ("c_battery.csv", "levels.csv", "headroom.csv", "stage_nearest.csv"),
    "exp03_rl-vs-frontier": ("verdict.json",),
}


def _git_text(repo: Path, ref: str, path: str) -> str | None:
    """The file's content at ref, or None if the ref or the file does not exist."""
    out = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{path}"], capture_output=True)
    return out.stdout.decode("utf-8", "replace") if out.returncode == 0 else None


def _has(text: str | None, marker: str | None) -> bool:
    return text is not None and (marker is None or marker in text)


def code_progress(repo: Path, item: Item) -> tuple[int, str]:
    """(percent, where) for one code item, by the rule in the module docstring."""
    def at(ref: str, path: str | None, marker: str | None = None) -> bool:
        return path is not None and _has(_git_text(repo, ref, path), marker)

    tested = item.test is None  # scripts have no test file of their own
    if at("develop", item.path, item.marker) and (tested or at("develop", item.test)):
        return 100, "develop"
    for branch in (f"origin/{SESSIONS[item.session]}", SESSIONS[item.session]):
        if at(branch, item.path, item.marker):
            if tested or at(branch, item.test):
                return 60, branch
            return 30, branch + " (시험 없음)"
    return 0, "-"


def measure_progress(root: Path) -> dict[str, tuple[int, list[str]]]:
    out = {}
    for name, files in EXPECTED.items():
        found = [f for f in files if (root / "exp" / name / f).is_file()]
        out[name] = (round(100 * len(found) / len(files)), found)
    return out


def training_progress(root: Path) -> dict[str, dict[int, float]]:
    """run -> {stage: best return_rate}. Empty cells (window not filled yet) are skipped."""
    out: dict[str, dict[int, float]] = {}
    for log in sorted((root / "logs").glob("*/train.csv")):
        best: dict[int, float] = {}
        with log.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("return_rate") in (None, "") or row.get("curriculum_stage") in (None, ""):
                    continue
                k = int(float(row["curriculum_stage"]))
                best[k] = max(best.get(k, 0.0), float(row["return_rate"]))
        out[log.parent.name] = best
    return out


def eval_progress(root: Path) -> dict[str, tuple[int, int]]:
    """record name -> (rows, distinct seeds)."""
    out = {}
    for rec in sorted((root / "eval").glob("*/records.csv")):
        with rec.open(newline="") as f:
            rows = list(csv.DictReader(f))
        out[rec.parent.name] = (len(rows), len({r["seed"] for r in rows}))
    return out


def scene_progress(root: Path) -> dict[str, int]:
    out = {}
    scenes = root / "scenes"
    if not scenes.is_dir():
        return out
    for d in sorted(scenes.iterdir()):
        if d.is_dir() and (d.name.startswith("scene") or d.name == "graphs"):
            out[d.name] = sum(1 for p in d.rglob("*") if p.suffix.lower() in (".gif", ".png", ".mp4"))
    return out


def report(repo: Path, root: Path) -> str:
    lines = ["# 진행률", "", "## 코드", ""]
    for session in SESSIONS:
        items = [i for i in ITEMS if i.session == session]
        got = [(i, *code_progress(repo, i)) for i in items]
        mean = sum(p for _, p, _ in got) / len(got)
        lines.append(f"### {session} ({SESSIONS[session]}): {mean:.0f}%")
        lines += [f"- {p:3d}%  {i.path}  [{where}]" for i, p, where in got]
        lines.append("")
    lines += ["## 측정", ""]
    for name, (pct, found) in measure_progress(root).items():
        lines.append(f"- {pct:3d}%  {name}  {', '.join(found) or '-'}")
    lines += ["", "## 학습 (단계별 최고 귀환 성공률 ÷ PROMOTE_RETURN_RATE)", ""]
    runs = training_progress(root)
    lines += [f"- {run}: " + ", ".join(f"단계 {k} {min(100, round(100 * v / c.PROMOTE_RETURN_RATE))}%"
                                     for k, v in sorted(best.items())) for run, best in runs.items()] or ["- 없음"]
    lines += ["", "## 평가 기록 (판 수, 건물 수)", ""]
    lines += [f"- {name}: {n}판, 건물 {s}개" for name, (n, s) in eval_progress(root).items()] or ["- 없음"]
    lines += ["", "## 장면 (gif·png·mp4 수)", ""]
    lines += [f"- {name}: {n}" for name, n in scene_progress(root).items()] or ["- 없음"]
    return "\n".join(lines)


def main() -> int:
    print(report(Path(c.repo_root()), c.OUTPUT_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
