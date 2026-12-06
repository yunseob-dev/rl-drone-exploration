"""scripts/exp07_map32.py (EXP-07 evaluation after training): checkpoint choice logic, and an end-to-end run with the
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


def test_predictor_follows_the_run(m7, monkeypatch, tmp_path):
    root = c.OUTPUT_ROOT
    if c.checkpoint_path("map_32_s2", 0).with_suffix(".json").exists():
        assert m7.predictor_for("map_32") == m7.PREDICTOR  # seed 0: the same file as before, results unchanged
        assert m7.predictor_for("map_32_s1") == "outputs/models/gainpred_s1/patch.pt"
        assert m7.predictor_for("map_32_s2") == "outputs/models/gainpred_s2/patch.pt"
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    assert m7.predictor_for("no_such_run") == m7.PREDICTOR  # nothing recorded: the seed-0 fallback
    meta = c.train_log_path("only_meta_32").parent
    meta.mkdir(parents=True)
    (meta / "meta.json").write_text(json.dumps({"predictor": "outputs/models/gainpred_s9/patch.pt"}))
    assert m7.predictor_for("only_meta_32") == "outputs/models/gainpred_s9/patch.pt"
    assert root.exists()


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
    monkeypatch.setattr(m7, "LEVELS", ("L0.25", "L0.625", "L1.0"))  # the choice levels only, to keep it short
    monkeypatch.setattr(m7, "PCTS", (0, 100))
    for lv in m7.LEVELS:
        ev.evaluate("gainlos", "stage4", "val", lv)
        ev.evaluate("hl_first_b", "stage4", "val", lv)
    assert m7.main(["--run", "sel_32", "--evaluate", "--summary", "--workers", "1"]) == 0
    meta = json.loads((c.exp_dir(m7.EXP) / "meta_sel_32.json").read_text())
    ch = meta["result"]["choice"]
    assert ch["chosen_pct"] in (0, 100) and set(ch["chosen_return_rates"]) == set(m7.LEVELS)
    choices = json.loads(m7.choices_path("ppo:sel_32:0", "L0.25").read_text())
    assert choices["observed"] and choices["slot0_rate"] == 1.0  # sel_32's 0% imitates slot 0
    assert choices["pred_patch_agree"] is not None and len(choices["decisions_per_episode"]) == 2
    assert json.loads(m7.choices_path("ppo:sel_32:100", "L0.25").read_text())["pred_patch_agree"] is None
    # --redo-choices rolls the 0 % batches again for their choices only: the records are kept byte for byte
    rec_path = c.eval_records_path(m7.name("ppo:sel_32:0", "L0.25"))
    before = rec_path.read_bytes()
    m7.choices_path("ppo:sel_32:0", "L0.25").write_text("{}")
    assert m7.main(["--run", "sel_32", "--evaluate", "--redo-choices", "--workers", "1"]) == 0
    assert rec_path.read_bytes() == before
    assert json.loads(m7.choices_path("ppo:sel_32:0", "L0.25").read_text())["pred_patch_agree"] == \
        choices["pred_patch_agree"]
    # the rolled records equal ordinary evaluation (deterministic policy)
    again = ev.run_batch("ppo:sel_32:0", "stage4", "val", "L0.25")
    assert [r.actions for r in again] == [r.actions for r in ev.load_records(m7.name("ppo:sel_32:0", "L0.25"))]
