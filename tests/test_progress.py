"""scripts/progress.py: the code rule on a throwaway git repo, and the output scans on a fake output root."""
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("progress", Path(__file__).resolve().parents[1] / "scripts/progress.py")
progress = importlib.util.module_from_spec(_spec)
sys.modules["progress"] = progress  # dataclasses look their module up here
_spec.loader.exec_module(progress)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _commit(repo, files: dict, msg: str):
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
        _git(repo, "add", rel)
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "develop")
    _commit(r, {"README": "x"}, "init")
    return r


def test_code_progress_follows_the_rule(repo):
    sensor = progress.Item("dev1", "src/drone_rl/sensor.py", "tests/test_sensor.py")
    doors = progress.Item("dev1", "src/drone_rl/mapgen.py", "tests/test_mapgen.py", "def generate_with_doors")
    assert progress.code_progress(repo, sensor) == (0, "-")
    (repo / ".worktrees/dev1/src/drone_rl").mkdir(parents=True)
    (repo / ".worktrees/dev1/src/drone_rl/sensor.py").write_text("pass")
    assert progress.code_progress(repo, sensor)[0] == 15
    _git(repo, "checkout", "-q", "-b", "feat/env-train")
    _commit(repo, {"src/drone_rl/sensor.py": "pass", "src/drone_rl/mapgen.py": "def generate():"}, "s")
    assert progress.code_progress(repo, sensor)[0] == 30
    assert progress.code_progress(repo, doors)[0] == 0  # the file exists but the function does not
    _commit(repo, {"tests/test_sensor.py": "pass"}, "t")
    assert progress.code_progress(repo, sensor) == (60, "feat/env-train")
    _git(repo, "checkout", "-q", "develop")
    _git(repo, "merge", "-q", "--no-ff", "-m", "m", "feat/env-train")
    assert progress.code_progress(repo, sensor) == (100, "develop")


def test_output_scans(tmp_path):
    root = tmp_path / "out"
    (root / "exp/exp02_baseline-headroom").mkdir(parents=True)
    (root / "exp/exp02_baseline-headroom/c_battery.csv").write_text("seed\n")
    log = root / "logs/ppo_smoke_16/train.csv"
    log.parent.mkdir(parents=True)
    with log.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["curriculum_stage", "return_rate"])
        w.writeheader()
        w.writerows([{"curriculum_stage": 1, "return_rate": ""}, {"curriculum_stage": 1, "return_rate": 0.5},
                     {"curriculum_stage": 1, "return_rate": 0.9}, {"curriculum_stage": 2, "return_rate": 0.4}])
    rec = root / "eval/nearest_stage4_pre_L0250/records.csv"
    rec.parent.mkdir(parents=True)
    rec.write_text("seed,rep\n1,0\n1,1\n2,0\n")
    for name, files in {"scene2_frontier": ["a.gif", "b.png", "c.txt"], "dev3_check": ["x.gif"]}.items():
        (root / "scenes" / name).mkdir(parents=True)
        for f in files:
            (root / "scenes" / name / f).write_text("")
    assert progress.measure_progress(root)["exp02_baseline-headroom"] == (25, ["c_battery.csv"])
    assert progress.measure_progress(root)["exp01_env-speed-and-3d-check"] == (0, [])
    assert progress.training_progress(root) == {"ppo_smoke_16": {1: 0.9, 2: 0.4}}
    assert progress.eval_progress(root) == {"nearest_stage4_pre_L0250": (3, 2)}
    assert progress.scene_progress(root) == {"scene2_frontier": 2}
    text = progress.report(tmp_path, root)
    assert "단계 1 100%" in text and "단계 2 50%" in text


def test_the_report_runs_on_this_repository():
    from drone_rl import contract as c
    assert "## 코드" in progress.report(Path(c.repo_root()), c.OUTPUT_ROOT)
