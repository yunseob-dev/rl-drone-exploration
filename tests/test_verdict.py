"""scripts/verdict.py (EXP-03), on stand-ins only.

hyp / hypx / val are replaced by a few training-range seeds and every stage building by a hand-made one; the PPO
policy is replaced by a rule-based one. Nothing here rolls a real hypothesis or validation building.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys

import pytest

from drone_rl import contract as c
from drone_rl import evaluate as ev
from drone_rl.core import repo_root
from drone_rl.frontier import make_frontier_policy

SMALL = c.parse_building([["S...", ".#..", "....", "..#."], ["....", "....", ".##.", "...."]])
HYP, HYPX, VAL = (100, 101, 102, 103, 104), tuple(range(110, 118)), (120, 121, 122)
FIXED = "> **고정 상태:** 10절 고정 (2026-12-02, 커밋 `abc1234`). 이 뒤로 고치지 않는다.\n"
DRAFT = "> **고정 상태:** 초안 (2026-11-30). 확정한 날짜와 커밋을 이 줄에 적는다.\n"


def fake_stage_building(k, seed):
    base = c.fixture_building() if seed % 2 == 0 else SMALL
    return c.finish_building(base.grid, base.start, seed, {"stage": k})


@pytest.fixture
def vd(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(ev, "_stage_building", fake_stage_building)
    for k, v in (("hyp", HYP), ("hypx", HYPX), ("val", VAL)):
        monkeypatch.setitem(c.SEED_SETS, k, v)
    real = ev.make_policy
    stand_in = {"ppo": "gainlos", "ppo+shield": "gainlos"}
    monkeypatch.setattr(ev, "make_policy", lambda spec, seed=0, *, sensor_radius=None:
                        make_frontier_policy(stand_in[ev.parse_policy_spec(spec)[0]])
                        if ev.parse_policy_spec(spec)[0] in stand_in else real(spec, seed, sensor_radius=sensor_radius))
    monkeypatch.setattr(c, "run_meta", lambda **extra: {"commit": "abc1234", "dirty": False, **extra})
    exp02 = c.exp_dir("exp02_baseline-headroom")
    exp02.mkdir(parents=True)
    (exp02 / "headroom.csv").write_text(
        "family,level,strongest_rule,mean_diff,ci_low,ci_high,n\n"
        "stage4,0.125,gainlos,0.09,0.08,0.10,200\nstage4,0.25,gainlos,0.22,0.20,0.24,200\n"
        "stage4,0.375,gainlos,0.09,0.08,0.10,200\nstage4,0.5,gainlos,0.03,0.02,0.04,200\n"
        "stage4,0.75,gainlos,0.004,0.003,0.005,200\nstage4,1.0,gainlos,0.0006,0.0005,0.0007,200\n"
        "stage2,0.25,gainlos,0.09,0.08,0.11,200\n")
    design = tmp_path / "design.md"
    design.write_text("# EXP-03\n\n" + FIXED)
    spec = importlib.util.spec_from_file_location("verdict", repo_root() / "scripts" / "verdict.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verdict"] = mod
    spec.loader.exec_module(mod)
    mod.design_path = lambda: design
    yield mod
    sys.modules.pop("verdict", None)


def gate4(vd, run="ppo_t_32", pct=100):
    for level in vd.stage4_levels():
        ev.evaluate(f"ppo:{run}:{pct}", "stage4", "val", f"L{level:g}")


def rec(seed, eff, *, success=True, method="gainlos", run=None, pct=None, family="stage4", level=0.25):
    return c.EpisodeRecord(
        method=method, run=run or method, pct=pct, family=family, seed=seed, size=8, height=4, level=level,
        battery0=20, rep=0, sensor_radius=c.SENSOR_RADIUS, success=success,
        fail_reason=None if success else c.FAIL_BATTERY_OUT, steps=10, coverage=eff,
        eff_coverage=eff if success else 0.0, battery_left=0, n_reachable=100, floor_cells=30, home_dist_end=0,
        returning_at_end=None if success else False, neg_margin_step=None, mean_z=0.0, decide_ms=0.0, actions=[6])


def test_fixed_state_needs_a_date_and_a_commit(vd, tmp_path):
    p = tmp_path / "d.md"
    for text, want in ((FIXED, True), (DRAFT, False),
                       ("> **고정 상태:** 고정 (2026-12-02).\n", False),
                       ("> **고정 상태:** 고정 (커밋 `abc1234`).\n", False), ("no line\n", False)):
        p.write_text(text)
        assert vd.fixed_state(p)[0] is want, text


def test_refuses_to_measure_before_the_criteria_are_fixed(vd, tmp_path):
    vd.design_path().write_text(DRAFT)
    gate4(vd)
    with pytest.raises(RuntimeError, match="not fixed"):
        vd.run_verdict("ppo_t_32", 100, ["L0.25"], curve_levels=(), workers=1)
    assert not any(p.name.startswith(("ppo_t_32_p100_stage4_hyp", "gainlos_stage4_hyp"))
                   for p in (c.OUTPUT_ROOT / "eval").iterdir())
    assert vd.main(["--run", "ppo_t_32", "--pct", "100", "--workers", "1"]) == 2


def test_refuses_dirty_code(vd, monkeypatch):
    gate4(vd)
    monkeypatch.setattr(c, "run_meta", lambda **extra: {"commit": "abc1234", "dirty": True, **extra})
    with pytest.raises(RuntimeError, match="dirty"):
        vd.run_verdict("ppo_t_32", 100, ["L0.25"], curve_levels=(), workers=1)


def test_missing_gate4_records_stop_the_verdict(vd):
    with pytest.raises(RuntimeError, match="gate-4"):
        vd.run_verdict("ppo_t_32", 100, ["L0.25"], curve_levels=(), workers=1)


def test_full_run_writes_verdict_and_diffs_and_measures_once(vd, capsys):
    gate4(vd)
    out = vd.run_verdict("ppo_t_32", 100, ["L0.25"], curve_levels=(), workers=1)
    assert list(out)[:3] == ["commit", "conditions", "levels"]
    cond = out["conditions"]
    assert (cond["headroom_ok"], cond["policy_return_ok"], cond["rule_return_ok"]) == (True, True, True)
    assert cond["sources"]["headroom_ok"]["max_mean_diff"] == 0.22
    assert cond["sources"]["policy_return_ok"]["mean"] == 1.0
    lv = out["levels"]["L0250"]
    assert lv["rule"] == "gainlos"  # EXP-02 strongest rule at 0.25
    # the stand-in policy is gainlos itself: every pair ties, mean_diff 0 -> rejected after one round
    assert lv["final"] == "rejected" and [r["seedset"] for r in lv["rounds"]] == ["hyp"]
    r0 = lv["rounds"][0]
    assert set(r0) == {"seedset", *c.VERDICT_KEYS} - {"diffs"} and r0["n"] == len(HYP) and r0["n_tie"] == len(HYP)
    d = c.exp_dir(vd.EXP)
    assert json.loads((d / "verdict.json").read_text()) == json.loads(json.dumps(out))
    with (d / "diffs_L0250_hyp.csv").open() as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["seed", "diff"] and [int(r[0]) for r in rows[1:]] == list(HYP)
    assert not (d / "diffs_L0250_hypx.csv").exists()
    names = {p.name for p in (c.OUTPUT_ROOT / "eval").iterdir()}
    for name in ("ppo_t_32_p100_stage4_hyp_L0250", "gainlos_stage4_hyp_L0250", "nearest_stage4_hyp_L0250",
                 "random_stage4_hyp_L0250", "oracle_stage4_hyp_L0250", "ppo_t_32_shield_p100_stage4_hyp_L0250"):
        assert name in names
    assert not any("hypx" in n for n in names)  # no round 2 without "deferred"
    # a second call reads every batch back instead of rolling it again
    path = c.eval_records_path("gainlos_stage4_hyp_L0250")
    before = path.read_text()
    capsys.readouterr()
    vd.run_verdict("ppo_t_32", 100, ["L0.25"], curve_levels=(), workers=1)
    log = capsys.readouterr().out
    assert "rolling" not in log and "reading gainlos_stage4_hyp_L0250" in log
    assert path.read_text() == before


def test_low_policy_return_on_val_is_undecidable(vd):
    for level in vd.stage4_levels():
        recs = [rec(s, 0.5, success=(s != 120), method="ppo", run="ppo_t_32", pct=100, level=level) for s in VAL]
        ev.save_records(recs, c.record_name("ppo", "ppo_t_32", "stage4", "val", f"L{level:g}", pct=100))
    out = vd.run_verdict("ppo_t_32", 100, ["L0.25"], curve_levels=(), workers=1)
    assert out["conditions"]["policy_return_ok"] is False
    assert out["conditions"]["sources"]["policy_return_ok"]["mean"] == pytest.approx(2 / 3)
    assert out["levels"]["L0250"]["final"] == "undecidable"


# --- design 10.1: the second round, on hypx alone

def fetcher(effs):
    """effs[(spec, seedset)] -> per-seed effective coverage, as records."""
    def fetch(spec, seedset):
        seeds = HYP if seedset == "hyp" else HYPX
        method = ev.parse_policy_spec(spec)[0]
        return [rec(s, e, method=method) for s, e in zip(seeds, effs[(spec, seedset)])]
    return fetch


OK = {"headroom_ok": True, "policy_return_ok": True, "rule_return_ok": True}


def test_deferred_goes_to_hypx_alone_and_can_end_supported(vd):
    effs = {("ppo:r:100", "hyp"): [0.52] * 5, ("gainlos", "hyp"): [0.5] * 5,  # +2%p: below min_diff -> deferred
            ("ppo:r:100", "hypx"): [0.6] * 8, ("gainlos", "hypx"): [0.5] * 8}  # +10%p on 8 of 8: p = 0.0078
    res = vd.decide_level(fetcher(effs), "gainlos", "ppo:r:100", lambda: OK, min_diff=0.03, alpha=0.05)
    assert [(r["seedset"], r["verdict"], r["n"]) for r in res["rounds"]] == [("hyp", "deferred", 5),
                                                                           ("hypx", "supported", 8)]
    assert res["final"] == "supported"  # round 2 alone decides, n is hypx only (not pooled)
    assert [s for s, _ in res["diffs"]["hypx"]] == list(HYPX)


def test_deferred_twice_is_not_confirmed(vd):
    effs = {("ppo:r:100", "hyp"): [0.52] * 5, ("gainlos", "hyp"): [0.5] * 5,
            ("ppo:r:100", "hypx"): [0.52] * 8, ("gainlos", "hypx"): [0.5] * 8}
    res = vd.decide_level(fetcher(effs), "gainlos", "ppo:r:100", lambda: OK, min_diff=0.03, alpha=0.05)
    assert [r["verdict"] for r in res["rounds"]] == ["deferred", "deferred"]
    assert res["final"] == vd.NOT_CONFIRMED


def test_rejected_or_supported_in_round_1_stops_there(vd):
    for pol, want in (([0.4] * 5, "rejected"), ([0.9] * 5, "deferred")):  # 5 wins: p = 0.0625 >= 0.05
        effs = {("ppo:r:100", "hyp"): pol, ("gainlos", "hyp"): [0.5] * 5,
                ("ppo:r:100", "hypx"): [0.5] * 8, ("gainlos", "hypx"): [0.5] * 8}
        res = vd.decide_level(fetcher(effs), "gainlos", "ppo:r:100", lambda: OK, min_diff=0.03, alpha=0.05)
        assert res["rounds"][0]["verdict"] == want
        assert len(res["rounds"]) == (1 if want == "rejected" else 2)


def test_rule_return_condition_and_level_tag(vd):
    ok, src = vd.rule_return_condition({"a": [rec(1, 0.5)], "b": [rec(1, 0.5), rec(2, 0.3, success=False)]})
    assert ok is False and src["return_rates"] == {"a": 1.0, "b": 0.5}
    assert vd.level_tag("L0.25") == "L0250" and vd.level_tag("L0.375") == "L0375"
    assert vd.stage4_levels() == (0.25, 0.625, 1.0)


def test_defaults_judge_the_three_tight_levels_and_measure_the_curve(vd):
    assert vd.VERDICT_LEVELS == ("L0.125", "L0.25", "L0.375")  # decision 18
    assert vd.CURVE_LEVELS == ("L0.5", "L0.75", "L1.0")
    import inspect
    sig = inspect.signature(ev.paired_verdict).parameters
    assert (sig["min_diff"].default, sig["alpha"].default) == (0.03, 0.05)  # EXP-03 10.1, fixed at e3fcc62
    gate4(vd)
    out = vd.run_verdict("ppo_t_32", 100, workers=1)
    assert list(out["levels"]) == ["L0125", "L0250", "L0375"]
    assert all(lv["rule"] == "gainlos" for lv in out["levels"].values())
    assert list(out["curve"]) == ["L0500", "L0750", "L1000"]
    assert out["curve"]["L1000"] == ["ppo_t_32_p100_stage4_hyp_L1000", "gainlos_stage4_hyp_L1000",
                                     "nearest_stage4_hyp_L1000", "random_stage4_hyp_L1000", "oracle_stage4_hyp_L1000",
                                     "ppo_t_32_shield_p100_stage4_hyp_L1000"]
    assert all(c.eval_records_path(n).exists() for names in out["curve"].values() for n in names)
    d = c.exp_dir(vd.EXP)
    assert not (d / "diffs_L1000_hyp.csv").exists() and (d / "diffs_L0125_hyp.csv").exists()


def test_the_real_design_document_is_fixed(vd):
    real = repo_root() / "docs/research/03.Experiments/EXP-03_rl-vs-frontier/00_실험_설계.md"
    fixed, line = vd.fixed_state(real)
    assert fixed, line


def test_report_makes_markdown_tables_from_the_verdict(vd, capsys):
    gate4(vd)
    vd.run_verdict("ppo_t_32", 100, ["L0.25"], curve_levels=("L1.0",), workers=1)
    capsys.readouterr()
    assert vd.main(["--report"]) == 0
    text = capsys.readouterr().out
    assert (c.exp_dir(vd.EXP) / "summary.md").read_text().strip() == text.strip()
    assert "### 판정" in text and "| L0250 | gainlos | hyp | 5 |" in text and "| rejected | rejected |" in text
    assert "넘을 여지 5%p 이상 (EXP-02) | True | 최대 0.2200 (L0.25)" in text
    # every method of section 4 at the judged level and the curve level
    for tag in ("L0250", "L1000"):
        rows = [ln for ln in text.splitlines() if ln.startswith(f"| {tag} | ") and "[" in ln]
        assert len(rows) == 6, tag
    assert "이득 ÷ 거리 (가림) ← 비교 상대" in text
    with pytest.raises(SystemExit):
        vd.main(["--workers", "1"])  # measuring needs --run and --pct
