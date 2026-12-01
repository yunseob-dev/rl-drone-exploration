"""scripts/eval_policy.py and scripts/eval_summary.py (dev2), on the stand-ins of test_evaluate.py."""
from __future__ import annotations

import csv
import importlib.util
import io
import json

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.fake_env import FakeEnv



def load(name):
    from drone_rl.core import repo_root

    spec = importlib.util.spec_from_file_location(name, repo_root() / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch, tmp_path):
    fixture = c.fixture_building()
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "_stage_building", lambda k, seed: c.finish_building(fixture.grid, fixture.start, seed))
    monkeypatch.setattr(ev, "_make_env", lambda shield, sensor_radius: FakeEnv(shield=shield))
    monkeypatch.setitem(c.SEED_SETS, "val", c.VAL_SEEDS[:10])  # 10 of 50: keeps the run short
    monkeypatch.setitem(c.SEED_SETS, "pre", c.PRE_SEEDS[:10])


def test_eval_policy_saves_records_and_prints_a_summary(capsys):
    assert load("eval_policy").main(["--policy", "nearest", "--family", "stage2", "--seeds", "val",
                                     "--battery", "L0.5"]) == 0
    out = capsys.readouterr().out
    assert "nearest_stage2_val_L0500" in out and "return_rate 1.000" in out
    assert len(ev.load_records("nearest_stage2_val_L0500")) == len(c.SEED_SETS["val"])


def test_eval_policy_reps_and_name(capsys):
    load("eval_policy").main(["--policy", "random", "--family", "stage2", "--seeds", "pre", "--battery", "B20",
                              "--reps", "2", "--name", "rand_pre"])
    assert len(ev.load_records("rand_pre")) == 2 * len(c.SEED_SETS["pre"])


def test_eval_summary_prints_one_row_per_name(capsys):
    ev.evaluate("nearest", "stage2", "val", "L0.5")
    ev.evaluate("gain", "stage2", "val", "L0.5")
    capsys.readouterr()
    load("eval_summary").main(["nearest_stage2_val_L0500", "gain_stage2_val_L0500"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("name")
    assert lines[1].startswith("nearest_stage2_val_L0500") and " 10 " in lines[1]


def fake_load_policy(calls):
    """Stands in for ppo.load_policy: a 'stochastic' policy draws from torch's global generator, like
    model.predict(..., deterministic=False); a deterministic one takes the first legal action."""
    import torch

    def load(path, **kw):
        calls.append(kw)
        stochastic = kw.get("deterministic", True) is False

        def policy(obs, mask, state):
            legal = [a for a in range(len(mask)) if mask[a]]
            return legal[int(torch.randint(len(legal), (1,)))] if stochastic else legal[0]
        return policy
    return load


def test_stochastic_diagnostic_is_reproducible_and_kept_apart(monkeypatch, capsys):
    import drone_rl.ppo as ppo

    calls = []
    monkeypatch.setattr(ppo, "load_policy", fake_load_policy(calls))
    mod = load("eval_policy")
    args = ["--policy", "ppo:p_16:100", "--family", "stage2", "--seeds", "val", "--battery", "L0.5", "--reps", "2",
            "--stochastic"]
    assert mod.main(args) == 0
    name = "p_16_p100_stage2_val_L0500"
    path = c.OUTPUT_ROOT / "eval_diag" / "stochastic" / name / "records.csv"
    first = path.read_text()
    assert calls == [{"deterministic": False}]
    assert not c.eval_records_path(name).exists()  # never where a verdict reads
    meta = json.loads((path.parent / "meta.json").read_text())
    assert meta["stochastic"] is True and meta["reps"] == 2
    assert mod.main(args) == 0
    recs = [c.EpisodeRecord.from_row(r) for r in csv.DictReader(path.open())]
    again = [c.EpisodeRecord.from_row(r) for r in csv.DictReader(io.StringIO(first))]
    assert [r.actions for r in recs] == [r.actions for r in again]  # same torch seeds, same episodes
    assert recs[0].actions != recs[1].actions  # rep 0 and rep 1 of one building differ
    assert "stochastic, diagnostic" in capsys.readouterr().out


def test_deterministic_default_is_unchanged(monkeypatch):
    import drone_rl.ppo as ppo

    calls = []
    monkeypatch.setattr(ppo, "load_policy", fake_load_policy(calls))
    load("eval_policy").main(["--policy", "ppo:p_16:100", "--family", "stage2", "--seeds", "val", "--battery", "L0.5"])
    assert calls and all(kw == {} for kw in calls)  # load_policy(path) exactly as before
    assert c.eval_records_path("p_16_p100_stage2_val_L0500").exists()
    assert not (c.OUTPUT_ROOT / "eval_diag").exists()
