"""Check pictures of dev3's drawing code, written to scene_dir("dev3_check"). Owned by drone-dev3.

Not a scene and not a measurement. The building is contract.fixture_building() (8x8x4); episodes run in the
real DroneExploreEnv. Graphs drawn from hand-made records are named *_fake.png. Run from a clean checkout:
    uv run python scripts/scene_check.py
"""
from __future__ import annotations

import numpy as np

from drone_rl import contract as c
from drone_rl import plots, record, viewer
from drone_rl.env import DroneExploreEnv
from drone_rl.evaluate import make_policy, summarize, to_record
from drone_rl.rollout import run_episode

OUT = c.scene_dir("dev3_check")
LEVELS = (0.5, 1.0, 1.5)
METHODS = ("random", "nearest", "gain")
BIG = "stage4:100"


def main() -> None:
    b = c.fixture_building()
    env = DroneExploreEnv()
    battery = c.battery_for(b, 1.0)
    near = run_episode(env, make_policy("nearest"), b, battery)
    rand = run_episode(env, make_policy("random", seed=1), b, battery)

    frames = record.trace_frames(near, title="nearest  fixture  L1.0")
    record.write_gif(frames, OUT / "top.gif")
    record.write_still(frames[-1], OUT / "top_last.png")
    record.write_still(record.trace_frames(near, view="layers")[-1], OUT / "layers_last.png")
    sbs = record.side_by_side([near, rand], ["nearest", "random"], title="fixture  L1.0")
    record.write_gif(sbs, OUT / "sbs.gif")
    record.write_still(sbs[-1], OUT / "sbs_last.png")
    viewer.write_html(near, OUT / "viewer_fixture.html", title="nearest  fixture 8x8x4  L1.0 (확인용)",
                      inline=False)

    # A real 32x32x6 building from the training seed range (scene seeds come later from video-plan.md rules).
    from drone_rl.evaluate import parse_battery, parse_building_spec

    big = parse_building_spec(BIG)
    bat, _ = parse_battery("L0.5", big)
    tr = run_episode(env, make_policy("nearest"), big, bat)
    frames = record.trace_frames(tr, title=f"nearest  {BIG}  L0.5")
    record.write_gif(frames, OUT / "top_stage4_100.gif")
    record.write_still(frames[-1], OUT / "top_stage4_100_last.png")
    record.write_still(record.trace_frames(tr, view="layers")[-1], OUT / "layers_stage4_100_last.png")
    viewer.write_html(tr, OUT / "viewer_stage4_100.html", title=f"nearest  {BIG}  L0.5 (확인용)", inline=False)

    # Graphs from episodes on the one fixture building at several battery levels (not a measurement: one building).
    recs = {}
    for m in METHODS:
        recs[m] = []
        for lv in LEVELS:
            bat = c.battery_for(b, lv)
            tr = run_episode(env, make_policy(m, seed=1), b, bat)
            recs[m].append(to_record(tr, method=m, run=m, pct=None, family="fixture", level=lv,
                                     rep=0, sensor_radius=c.SENSOR_RADIUS))
    plots.battery_curve(recs, summarize=summarize).savefig(OUT / "g1_fixture.png", dpi=80)
    plots.margin_hist(recs).savefig(OUT / "g4_fixture.png", dpi=80)
    traces = {m: [run_episode(env, make_policy(m, seed=1), b, battery)] for m in METHODS}
    plots.height_hist(traces).savefig(OUT / "g5_fixture.png", dpi=80)

    # Graph 2 needs many buildings; until there are records it is drawn from a hand-made verdict.
    rng = np.random.default_rng(0)
    diffs = [(3_000_000 + i, float(d)) for i, d in enumerate(rng.normal(0.01, 0.05, 40))]
    pos = sum(d > 1e-12 for _, d in diffs)
    neg = sum(d < -1e-12 for _, d in diffs)
    fake = {"n": 40, "mean_policy": 0.5, "mean_rule": 0.49, "mean_diff": float(np.mean([d for _, d in diffs])),
            "n_pos": pos, "n_neg": neg, "n_tie": 40 - pos - neg, "p": 0.5, "verdict": "deferred", "diffs": diffs}
    plots.paired_bars(fake).savefig(OUT / "g2_fake.png", dpi=80)

    c.write_run_meta(OUT, purpose="dev3 check pictures (not a scene)", building="fixture", env="DroneExploreEnv",
                     battery="L1.0", big_building=BIG, big_battery="L0.5", policies=["nearest", "random:1"], graph_levels=list(LEVELS),
                     graph_methods=list(METHODS), fake=["g2_fake.png (hand-made verdict)"])
    print(OUT)


if __name__ == "__main__":
    main()
