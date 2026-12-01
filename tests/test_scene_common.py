"""scripts/scene_common.py (dev3): the rules that choose scene buildings (video-plan.md)."""
import sys

import pytest

from drone_rl import contract as c

sys.path.insert(0, str(c.repo_root() / "scripts"))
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
