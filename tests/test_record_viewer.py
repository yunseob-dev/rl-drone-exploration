"""scripts/record_viewer.py (dev3): 3D viewer recording (decision 20)."""
import json
import sys

import imageio.v2 as iio2
import numpy as np
import pytest

from drone_rl import contract as c

sys.path.insert(0, str(c.repo_root() / "scripts"))
import record_viewer as rv  # noqa: E402


def _chromium_ok() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            rv.launch(pw).close()
        return True
    except Exception:  # noqa: BLE001
        return False


needs_chromium = pytest.mark.skipif(not _chromium_ok(), reason="no Chromium for playwright")


def test_frame_plan():
    assert rv.frame_plan(2, frames_per_step=2, hold_frames=3) == [0, 0, 1, 1, 2, 2, 2, 2, 2]


def test_camera_turns():
    a = rv.camera(0, azim=0.0, deg_per_frame=90.0, elev=1.0, radius=2.0)
    b = rv.camera(1, azim=0.0, deg_per_frame=90.0, elev=1.0, radius=2.0)
    assert a == pytest.approx({"x": 2.0, "y": 0.0, "z": 1.0})
    assert b["x"] == pytest.approx(0.0, abs=1e-12) and b["y"] == pytest.approx(2.0)


@needs_chromium
def test_record_short_episode(tmp_path):
    argv = ["--policy", "nearest", "--building", "fixture", "--battery", "B6", "--out-dir", str(tmp_path),
            "--name", "v", "--width", "320", "--height", "240", "--fps", "5", "--frames-per-step", "2",
            "--hold", "0.4", "--gif-every", "2", "--gif-width", "160", "--stills", "0,last", "--fake"]
    frames = rv.main(argv)
    out = tmp_path / "v"
    m = json.loads((out / "meta.json").read_text())
    steps = m["steps"]
    assert len(frames) == 2 * (steps + 1) + 2 == m["frames"]
    assert frames[0].shape == (240, 320, 3)
    for name in ("v.mp4", "v_preview.gif", "v.html", "v_step000.png", f"v_step{steps:03d}.png"):
        assert (out / name).exists(), name
    with iio2.get_reader(out / "v.mp4") as r:
        assert r.count_frames() == len(frames)
    again = rv.main(argv)  # the same arguments give the same frames
    assert all(np.array_equal(a, b) for a, b in zip(frames, again))


def test_record_trace_rejects_unknown_option(tmp_path):
    with pytest.raises(TypeError):
        rv.record_trace(None, tmp_path, "x", what={}, colour="red")


@needs_chromium
def test_record_trace_from_a_trace(tmp_path):
    from drone_rl.env import DroneExploreEnv
    from drone_rl.evaluate import make_policy
    from drone_rl.rollout import run_episode

    tr = run_episode(DroneExploreEnv(), make_policy("nearest"), c.fixture_building(), 4)
    frames = rv.record_trace(tr, tmp_path, "t", what={"policy": "nearest"}, fake=True, width=320, height=240,
                             fps=5, frames_per_step=1, hold=0.0, stills="last")
    assert len(frames) == len(tr.cells)
    assert (tmp_path / "t" / "t.mp4").exists() and (tmp_path / "t" / "meta.json").exists()


def test_hstack_videos(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    rv.write_mp4([np.full((40, 64, 3), 10 * i, np.uint8) for i in range(5)], a, 5)
    rv.write_mp4([np.full((40, 64, 3), 200, np.uint8) for _ in range(3)], b, 5)
    n = rv.hstack_videos([a, b], tmp_path / "ab.mp4", fps=5, width=32, gap=4, still=tmp_path / "ab.png")
    assert n == 5
    with iio2.get_reader(tmp_path / "ab.mp4") as r:
        f = r.get_data(0)
        assert r.count_frames() == 5 and f.shape[1] == 32 + 4 + 32
    assert (tmp_path / "ab.png").exists()


def test_hstack_videos_footer(tmp_path):
    a = tmp_path / "a.mp4"
    rv.write_mp4([np.full((40, 64, 3), 10 * i, np.uint8) for i in range(3)], a, 5)
    rv.hstack_videos([a, a], tmp_path / "f.mp4", fps=5, width=64, gap=4, footer=["one", "two"])
    with iio2.get_reader(tmp_path / "f.mp4") as r:
        assert r.get_data(0).shape[0] > 40  # the footer lines are added under the frame
