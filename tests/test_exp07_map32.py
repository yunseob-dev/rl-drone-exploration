"""scripts/exp07_map32.py (EXP-07 evaluation): gate 1 and checkpoint choice logic, and an end-to-end run with the
sel_32 checkpoints on training-seed buildings (never val, hyp or eval here)."""
from __future__ import annotations

import importlib
import json
import sys

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.core import repo_root


@pytest.fixture
def m7(monkeypatch):
    monkeypatch.syspath_prepend(str(repo_root() / "scripts"))
    for n in ("exp07_map32", "measure_headroom"):
        sys.modules.pop(n, None)
    yield importlib.import_module("exp07_map32")
    for n in ("exp07_map32", "measure_headroom"):
        sys.modules.pop(n, None)


def row(policy, level, eff, diff, ret=1.0, agree=None, p0diff=None):
    return {"policy": policy, "level": level, "return_rate": ret, "eff_coverage_mean": eff,
            "diff_vs_gainlos_mean": diff, "pred_patch_agree": agree, "diff_vs_p000_mean": p0diff}


def test_gate1_rows(m7):
    tight = m7.TIGHT
    ok = [row("ppo:r:0", lv, 0.5, 0.03, agree=0.97) for lv in tight]
    assert m7.gate1(ok, "r")["row"] == 1
    low = [row("ppo:r:0", lv, 0.5, 0.01, agree=0.97) for lv in tight]
    assert m7.gate1(low, "r")["row"] == 2
    bad_return = [row("ppo:r:0", lv, 0.5, 0.03, ret=0.98 if lv == "L0.25" else 1.0, agree=0.97) for lv in tight]
    assert m7.gate1(bad_return, "r")["row"] == 0
    bad_agree = [row("ppo:r:0", lv, 0.5, 0.03, agree=0.9 if lv == "L0.125" else 0.97) for lv in tight]
    assert m7.gate1(bad_agree, "r")["row"] == 0
    assert m7.gate1(ok, "r")["tight_mean_diff_vs_gainlos"] == pytest.approx(0.03)


def test_choice_takes_the_best_and_ties_to_the_larger_pct(m7):
    rows = []
    for p, eff in ((0, 0.6), (25, 0.7), (50, 0.7), (100, 0.65)):
        for lv in m7.LEVELS:
            rows.append(row(f"ppo:r:{p}", lv, eff, 0.0, p0diff=eff - 0.6))
    ch = m7.choose(rows, "r")
    assert ch["chosen_pct"] == 50 and ch["chosen_minus_p000_tight_mean"] == pytest.approx(0.1)
    assert ch["section_4_2_reading"] == "the RL stage added"
    rows0 = [r for r in rows if r["policy"] == "ppo:r:0"] + [
        dict(r, eff_coverage_mean=0.5) for r in rows if r["policy"] != "ppo:r:0"]
    assert m7.choose(rows0, "r")["section_4_2_reading"].startswith("0% chosen")


@pytest.mark.slow
def test_end_to_end_with_sel32_on_training_seeds(m7, monkeypatch, tmp_path):
    real_ckpt = c.checkpoint_path
    if not real_ckpt("sel_32", 0).exists():
        pytest.skip("sel_32 checkpoints not in this checkout")
    root = c.OUTPUT_ROOT  # the real checkpoints, read before OUTPUT_ROOT moves to tmp
    monkeypatch.setattr(c, "checkpoint_path", lambda run, pct: root / "checkpoints" / run / f"ckpt_p{pct:03d}.zip")
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setitem(c.SEED_SETS, "val", (100, 101))  # training seeds stand in for val
    monkeypatch.setattr(m7, "PREDICTOR", str(repo_root() / m7.PREDICTOR))
    for lv in m7.TIGHT:
        ev.evaluate("gainlos", "stage4", "val", lv)
        ev.evaluate("hl_first_b", "stage4", "val", lv)
    assert m7.main(["--run", "sel_32", "--gate1", "--evaluate", "--summary", "--workers", "1"]) == 0
    meta = json.loads((c.exp_dir(m7.EXP) / "meta_sel_32_gate1.json").read_text())
    res = meta["result"]
    assert set(res["pred_patch_agree"]) == set(m7.TIGHT) and res["returns_all_1"] is True
    ch = json.loads(m7.choices_path("ppo:sel_32:0", "L0.25").read_text())
    assert ch["observed"] and 0 <= ch["slot0_rate"] <= 1 and len(ch["decisions_per_episode"]) == 2
    # the rolled records equal ordinary evaluation (deterministic policy)
    again = ev.run_batch("ppo:sel_32:0", "stage4", "val", "L0.25")
    assert [r.actions for r in again] == [r.actions for r in ev.load_records(m7.name("ppo:sel_32:0", "L0.25"))]
