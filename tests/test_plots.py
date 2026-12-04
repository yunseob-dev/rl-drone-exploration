"""plots.py (dev3). docs/dev/04-test-plan.md, render/record/plots/viewer row 6.

evaluate is not merged yet, so summaries and verdicts are hand-made dicts with SUMMARY_KEYS / VERDICT_KEYS.
"""
import csv
import warnings

import numpy as np
import pytest
from matplotlib.figure import Figure

from drone_rl import contract as c
from drone_rl import plots
from drone_rl.fake_env import FakeEnv
from drone_rl.rollout import random_policy, run_episode


def _rec(method, seed, level, success, cov, left):
    return c.EpisodeRecord(
        method=method, run=method, pct=None, family="stage4", seed=seed, size=32, height=6, level=level,
        battery0=100, rep=0, sensor_radius=c.SENSOR_RADIUS, success=success,
        fail_reason=None if success else c.FAIL_BATTERY_OUT, steps=90, coverage=cov,
        eff_coverage=cov if success else 0.0, battery_left=left if success else 0, n_reachable=500,
        floor_cells=200, home_dist_end=0 if success else 4, returning_at_end=None if success else True,
        neg_margin_step=None, mean_z=1.5, decide_ms=1.0, actions=[0, 1, 6])


def _records():
    rng = np.random.default_rng(0)
    out = {}
    for m in ("nearest", "ppo"):
        recs = []
        for level in (0.25, 0.5, 1.0, None):
            for s in range(10):
                recs.append(_rec(m, 3_000_000 + s, level, bool(rng.random() < 0.8), float(rng.random()),
                                 int(rng.integers(0, 30))))
        out[m] = recs
    return out


def _fake_summarize(records):
    assert all(r.level == records[0].level for r in records)
    n = len(records)
    ok = [r for r in records if r.success]
    rate = len(ok) / n
    s = {k: None for k in c.SUMMARY_KEYS}
    s.update(n=n, n_success=len(ok), return_rate=rate, return_ci_low=max(0.0, rate - 0.1),
             return_ci_high=min(1.0, rate + 0.1), eff_coverage_mean=sum(r.eff_coverage for r in records) / n,
             coverage_mean=sum(r.coverage for r in records) / n)
    return s


def _verdict():
    diffs = [(3_000_000 + i, d) for i, d in enumerate([0.05, -0.02, 0.0, 0.11, 0.03, -0.07])]
    return {"n": 6, "mean_policy": 0.5, "mean_rule": 0.48, "mean_diff": 0.0167, "n_pos": 3, "n_neg": 2,
            "n_tie": 1, "p": 1.0, "verdict": "deferred", "diffs": diffs}


def _save(fig, tmp_path, name):
    assert isinstance(fig, Figure)
    path = tmp_path / name
    fig.savefig(path)
    assert path.exists() and path.stat().st_size > 0


def test_verdict_fixture_has_contract_keys():
    assert set(_verdict()) == set(c.VERDICT_KEYS)


def test_battery_curve(tmp_path):
    fig = plots.battery_curve(_records(), summarize=_fake_summarize)
    ax = fig.axes[0]
    assert len(ax.lines) == 2 and all(len(line.get_xdata()) == 3 for line in ax.lines)  # level None left out
    _save(fig, tmp_path, "g1.png")


def test_paired_bars(tmp_path):
    fig = plots.paired_bars(_verdict())
    assert len(fig.axes[0].patches) == 6
    _save(fig, tmp_path, "g2.png")


def test_training_curve(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    path = c.train_log_path("ppo_test_16")
    path.parent.mkdir(parents=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=c.TRAIN_LOG_COLUMNS)
        w.writeheader()
        for i in range(12):
            stage = 1 if i < 5 else 2
            w.writerow({"global_step": 4096 * (i + 1), "episodes": 10 * i, "curriculum_stage": stage, "size": 16,
                        "height": 4, "return_rate": "" if i == 0 else 0.07 * i,
                        "eff_coverage_mean": "" if i == 0 else 0.05 * i, "coverage_mean": 0.06 * i,
                        "ep_len_mean": 50, "ep_reward_mean": 1.0, "fps": 300})
    fig = plots.training_curve("ppo_test_16")
    _save(fig, tmp_path, "g3.png")


def test_margin_hist(tmp_path):
    _save(plots.margin_hist(_records()), tmp_path, "g4.png")


def test_height_hist(tmp_path):
    b = c.fixture_building()
    traces = {f"s{s}": [run_episode(FakeEnv(), random_policy(s), b, 20)] for s in (1, 2)}
    _save(plots.height_hist(traces), tmp_path, "g5.png")


def test_font_warning_when_missing(monkeypatch):
    monkeypatch.setattr(plots, "korean_font", lambda: None)
    monkeypatch.setattr(plots, "_font_done", False)
    with pytest.warns(UserWarning):
        plots.setup_fonts()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plots.setup_fonts()  # warns only once


def test_battery_curve_with_evaluate_summarize(tmp_path):
    fig = plots.battery_curve(_records())  # default: drone_rl.evaluate.summarize
    assert len(fig.axes[0].lines) == 2
    _save(fig, tmp_path, "g1_real.png")


def test_battery_curve_dashed(tmp_path):
    fig = plots.battery_curve(_records(), summarize=_fake_summarize, dashed=["ppo"])
    styles = {line.get_label(): line.get_linestyle() for line in fig.axes[0].lines}
    assert styles["ppo"] == "--" and styles["nearest"] == "-"


def test_paired_bars_with_criterion(tmp_path):
    fig = plots.paired_bars({**_verdict(), "verdict": "not_confirmed"}, min_diff=0.03, title="L0.125 · hyp 6개")
    assert "차이를 확인하지 못했다" in fig.axes[0].get_title() and "L0.125" in fig.axes[0].get_title()
    _save(fig, tmp_path, "g2c.png")


def test_verdict_summary(tmp_path):
    r = {k: v for k, v in _verdict().items() if k != "diffs"}
    levels = {"L0.125": {"rounds": [{**r, "seedset": "hyp"}, {**r, "seedset": "hypx", "n": 800}],
                         "final": "not_confirmed"},
              "L0.25": {"rounds": [{**r, "seedset": "hyp", "mean_diff": 0.0446}], "final": "supported"}}
    fig = plots.verdict_summary(levels, min_diff=0.03, title="t")
    ax = fig.axes[0]
    assert len(ax.patches) == 3
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert "지지" in ticks[1] and "차이를 확인하지 못했다" in ticks[0]
    _save(fig, tmp_path, "g2s.png")


def test_design_history(tmp_path):
    stages = [{"title": f"{i}. t", "change": "c", "condition": "16칸", "source": "s", "return_rate": r,
               "diffs": {"검증": d, **({"판정": d - 0.5} if i > 2 else {})}, "note": "n" if i > 2 else ""}
              for i, (r, d) in enumerate([(0.25, -90.0), (0.97, -8.7), (1.0, 1.19), (1.0, 4.35)], 1)]
    fig = plots.design_history(stages, note="note")
    _save(fig, tmp_path, "dh.png")


def test_learning_panels(tmp_path):
    left = {"a": {"x": [1, 2, 3], "y": [0.1, 0.5, 0.9], "promotions": [2]}}
    right = {"s0": {"x": [0, 10, 20], "y": [0.8, 0.85, 0.86]}}
    fig = plots.learning_panels(left, right, left_xlabel="판", left_ylabel="귀환", right_xlabel="결정",
                                right_ylabel="유효", right_points={"s0": [(0, 0.87, "0%"), (20, 0.88, "100%")]},
                                right_line=("gainlos", 0.877), note="n")
    assert fig.axes[0].get_xlabel() == "판" and fig.axes[1].get_xlabel() == "결정"
    _save(fig, tmp_path, "g3.png")
