"""scripts/scene_common.py (dev3): the rules that choose scene buildings (video-plan.md)."""
import sys

import pytest

from drone_rl import contract as c

sys.path.insert(0, str(c.repo_root() / "scripts"))
sys.path.insert(0, str(c.repo_root() / "tests"))
import scene_common as sc  # noqa: E402


def test_closest_to_median_odd_and_even():
    assert sc.closest_to_median({5: 0.1, 3: 0.3, 9: 0.2}) == (9, 0.2)
    seed, med = sc.closest_to_median({1: 0.0, 2: 0.1, 3: 0.3, 4: 0.4})  # median = mean of middle two = 0.2
    assert med == pytest.approx(0.2)
    assert seed == 2  # 0.1 and 0.3 are equally close: smaller seed


def test_closest_to_median_needs_values():
    with pytest.raises(ValueError):
        sc.closest_to_median({})


def test_turn_back_step():
    assert sc.turn_back_step([0, 1, 2, 3, 2, 1, 0]) == 3
    assert sc.turn_back_step([0, 1, 2, 1, 2, 3, 3, 1, 0]) == 5  # the plateau 3, 3 does not grow
    assert sc.turn_back_step([0, 1, 2, 3]) == 3  # never turned back: the last step
    assert sc.turn_back_step([0]) == 0


def test_middle_level_and_specs():
    lo, hi = c.stage(4)["levels"]
    assert sc.middle_level(4) == pytest.approx((lo + hi) / 2)
    assert sc.level_spec(0.625) == "L0.625" and sc.level_of("L0.625") == 0.625


def test_out_dir_fake_goes_to_check_folder():
    path = sc.out_dir("scene_test_x", fake=True)
    try:
        assert path == c.scene_dir("dev3_check") / "scene_test_x" and path.is_dir()
    finally:
        path.rmdir()


def test_write_selection(tmp_path):
    import json

    sc.write_selection(tmp_path, rule="r", chosen={"building": "stage4:1"}, n_match=1, n_total=200, fake=True)
    data = json.loads((tmp_path / "selection.json").read_text())
    assert data["n_match"] == 1 and data["n_total"] == 200 and data["fake"] is True


def test_is_dirty_ignores_outputs():
    assert isinstance(sc.is_dirty(), bool)


def test_fake_gif_is_thinned(tmp_path):
    import imageio.v3 as iio
    import numpy as np

    frames = [np.full((4, 4, 3), i, np.uint8) for i in range(200)]
    n = iio.imread(sc.write_gif(frames, tmp_path / "f.gif", fake=True), index=None).shape[0]
    assert n <= sc.FAKE_GIF_FRAMES + 1
    last = iio.imread(tmp_path / "f.gif", index=n - 1)
    assert int(last[0, 0, 0]) == 199  # the last frame is kept
    assert iio.imread(sc.write_gif(frames, tmp_path / "r.gif", fake=False), index=None).shape[0] == 200


def test_decision_marks():
    dec = [None, {"goal": (0, 1, 1), "cands": [(0, 2, 2), (0, 1, 1)], "rank": 1},
           {"goal": (0, 2, 2), "cands": [(0, 2, 2)], "rank": 0}, {"goal": None, "cands": [], "rank": None}]
    marks, notes = sc.decision_marks(dec)
    assert marks[0] == [] and notes[0] == ""
    assert marks[1] == [((0, 2, 2), sc.CAND0_RGB), ((0, 1, 1), sc.GOAL_RGB)] and notes[1] == "goal=cand1"
    assert marks[2] == [((0, 2, 2), sc.GOAL_RGB)] and notes[2] == "goal=cand0"
    assert marks[3] == [] and notes[3] == "goal RETURN"


def test_decision_recorder_does_not_change_the_episode():
    import scene11_select_choice as s11
    from drone_rl.env import DroneExploreEnv
    from drone_rl.evaluate import make_policy
    from drone_rl.rollout import run_episode

    b = sc.parse_building_spec("stage4:100")
    battery = c.battery_for(b, 0.25)
    plain = run_episode(DroneExploreEnv(), make_policy("ppo:sel_32:50"), b, battery)
    rcd = s11.DecisionRecorder(make_policy("ppo:sel_32:50"))
    wrapped = run_episode(DroneExploreEnv(), rcd, b, battery)
    assert wrapped.actions == plain.actions
    dec = rcd.per_step(len(wrapped.cells) - 1)
    assert len(dec) == len(wrapped.cells) and dec[0] is not None and rcd.n_decisions >= 1
    assert all(d["goal"] is None or d["goal"] == d["cands"][d["rank"]] for d in dec)


def test_still_steps():
    import scene11_select_choice as s11

    assert s11.still_steps([3, 5, 40, 41, 90], 99) == [3, 40, 90]
    assert s11.still_steps([3, 5], 99) == [3]


def test_pair_scene_videos_share_frame_count(tmp_path):
    """Both 3D panels get the same number of frames (the shorter episode holds its end), so the turning camera
    shows the same angle in both panels of the side-by-side video."""
    import imageio.v2 as iio2
    import test_record_viewer as trv

    if not trv._chromium_ok():
        pytest.skip("no Chromium for playwright")
    from drone_rl.env import DroneExploreEnv
    from drone_rl.evaluate import make_policy, to_record
    from drone_rl.rollout import random_policy, run_episode

    b = c.fixture_building()
    long_tr = run_episode(DroneExploreEnv(), make_policy("nearest"), b, 8)  # 8 moves
    short_tr = run_episode(DroneExploreEnv(), random_policy(4), b, 8)  # lands after 2 moves
    recs = {lab: to_record(tr, method=m, run=m, pct=None, family="fixture", level=None, rep=0,
                           sensor_radius=c.SENSOR_RADIUS)
            for lab, tr, m in (("a", long_tr, "nearest"), ("b", short_tr, "random"))}
    assert len(long_tr.cells) > len(short_tr.cells)
    sc.pair_scene(tmp_path, "p_", recs, title="fixture  B8", fake=True, traces={"a": long_tr, "b": short_tr},
                  video_options={"width": 320, "height": 240, "hold": 0.0})
    counts = []
    for lab in ("a", "b"):
        with iio2.get_reader(tmp_path / f"p_{lab}_3d" / f"p_{lab}_3d.mp4") as r:
            counts.append(r.count_frames())
    assert counts[0] == counts[1] == max(len(long_tr.cells), len(short_tr.cells))


def test_pair_scene_does_not_tell_the_end_early(tmp_path, monkeypatch):
    """Labels of the top view and titles of the 3D videos carry no end result (it shows on the last frame)."""
    import types

    import numpy as np
    import record_viewer

    from drone_rl.env import DroneExploreEnv
    from drone_rl.evaluate import make_policy, to_record
    from drone_rl.rollout import run_episode

    b = c.fixture_building()
    tr = run_episode(DroneExploreEnv(), make_policy("nearest"), b, 8)
    rec = to_record(tr, method="nearest", run="nearest", pct=None, family="fixture", level=None, rep=0,
                    sensor_radius=c.SENSOR_RADIUS)
    seen = []
    def fake_side_by_side(traces, labels, **kwargs):
        seen.extend(labels)
        return [np.zeros((4, 4, 3), np.uint8)]

    monkeypatch.setattr(sc.record, "side_by_side", fake_side_by_side)
    monkeypatch.setattr(sc, "video", lambda *a, title, **k: seen.append(title))
    monkeypatch.setitem(sys.modules, "record_viewer", types.SimpleNamespace(
        parser=record_viewer.parser, hstack_videos=lambda *a, **k: 0))
    sc.pair_scene(tmp_path, "p_", {"a": rec}, title="fixture  B8", fake=True, traces={"a": tr})
    assert seen and not any("LANDED" in s or "BATTERY OUT" in s or "left" in s for s in seen)


def test_verdict_rounds_reads_exp03(tmp_path):
    import json

    import scene_graphs as sg

    v = {"criteria": {"min_diff": 0.03}, "levels": {"L0250": {"rule": "gainlos", "final": "supported", "rounds": [
        {"seedset": "hyp", "n": 2, "mean_diff": 0.01, "n_pos": 1, "n_neg": 1, "n_tie": 0, "p": 1.0,
         "verdict": "supported"}]}}}
    (tmp_path / "verdict.json").write_text(json.dumps(v))
    (tmp_path / "diffs_L0250_hyp.csv").write_text("seed,diff\n3000000,-0.05\n3000001,0.07\n")
    levels, min_diff = sg.verdict_rounds(tmp_path / "verdict.json", ["L0.25"])
    assert min_diff == 0.03 and levels["L0.25"]["final"] == "supported"
    assert levels["L0.25"]["rounds"][0]["diffs"] == [(3000000, -0.05), (3000001, 0.07)]
    assert sg.level_key("L0.125") == "L0125"


def test_design_history_check():
    import scene_design_history as h

    h.check("a", -9.234, -9.2, digits=1)
    h.check("b", 3.597, 3.60)
    with pytest.raises(SystemExit):
        h.check("c", 3.62, 3.60)
