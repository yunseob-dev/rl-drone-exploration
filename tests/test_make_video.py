"""scripts/make_video.py (dev3): the video draft assembler."""
import sys

import imageio.v2 as iio2
import numpy as np
import pytest

from drone_rl import contract as c

sys.path.insert(0, str(c.repo_root() / "scripts"))
import make_video as mv  # noqa: E402

W, H, FPS = 320, 180, 10


def _korean_font_or_skip():
    from drone_rl import plots

    if plots.korean_font() is None:
        pytest.skip("no Korean font installed (apt-get install -y fonts-nanum)")


@pytest.fixture()
def media(tmp_path):
    iio2.imwrite(tmp_path / "s.png", np.full((50, 100, 3), 200, np.uint8))  # 2:1 still -> black bars top/bottom
    with iio2.get_writer(tmp_path / "c.mp4", fps=FPS, macro_block_size=1) as w:
        for i in range(5):  # 0.5 s: shorter than its seconds -> last frame held
            w.append_data(np.full((90, 160, 3), 40 * i, np.uint8))
    iio2.mimsave(tmp_path / "g.gif", [np.full((40, 40, 3), v, np.uint8) for v in (0, 120, 240)], duration=100)
    return tmp_path


def storyboard(extra=None):
    return {"resolution": [W, H], "fps": FPS, "segments": [
        {"id": "s01", "title": "구간 하나", "start": 0, "end": 2,
         "visuals": [{"kind": "card", "text": "제목\n부제", "seconds": 1}, {"kind": "still", "path": "s.png", "seconds": 1}],
         "subtitles": [{"t": 0.0, "text": "첫 자막"}, {"t": 1.0, "text": "둘째 자막"}]},
        {"id": "s02", "title": "구간 둘", "start": 2, "end": 4,
         "visuals": [{"kind": "clip", "path": "c.mp4", "seconds": 1, "speed": 1},
                     {"kind": "clip", "path": "g.gif", "seconds": 0.5, "speed": 2}],
         "subtitles": []}] + (extra or [])}


def test_check_storyboard(media):
    assert mv.check_storyboard(storyboard(), media) == []
    bad = storyboard([{"id": "s03", "start": 5, "end": 6, "visuals": [{"kind": "clip", "path": "nope.mp4", "seconds": 1}],
                       "subtitles": [{"t": 3, "text": "x"}]}])
    problems = " ".join(mv.check_storyboard(bad, media))
    assert "missing file nope.mp4" in problems and "starts at 5" in problems and "outside the segment" in problems


def test_render_length_and_size(media, tmp_path):
    _korean_font_or_skip()
    out = tmp_path / "v.mp4"
    info = mv.render(storyboard(), out, root=media)
    assert info["frames"] == 4 * FPS and info["seconds"] == pytest.approx(4.0)
    with iio2.get_reader(out) as r:
        assert r.count_frames() == 4 * FPS
        assert r.get_data(0).shape == (H, W, 3)
        mid_still = r.get_data(int(1.5 * FPS))
    # segment s01 has a title and subtitles: the still sits between them, so neither area shows the still
    assert mid_still[H - 3, 5].max() < 100 and mid_still[1, 5].max() < 100 and mid_still[H // 2, W // 2].min() > 150
    names = mv.stills(out, storyboard(), tmp_path / "st")
    assert names == ["s01.png", "s02.png"] and (tmp_path / "st" / "s01.png").exists()


def test_subtitle_at_and_fit():
    subs = [{"t": 0.0, "text": "a"}, {"t": 1.0, "text": "b"}]
    assert mv.subtitle_at(subs, 0.5) == "a" and mv.subtitle_at(subs, 1.0) == "b" and mv.subtitle_at([], 0) is None
    img = mv.fit(np.full((10, 40, 3), 255, np.uint8), 40, 40)
    assert img.shape == (40, 40, 3) and img[0, 20].max() == 0 and img[20, 20].min() == 255


def test_fit_leaves_the_title_and_subtitle_rows():
    img = mv.fit(np.full((90, 160, 3), 255, np.uint8), 160, 90, area=(10, 70))
    assert img[:10, :].max() == 0 and img[75:, :].max() == 0 and img[40, 80].min() == 255
    assert mv.title_band(720) > round(mv.TITLE_SIZE * 720)


def test_render_skips_without_korean_font(monkeypatch):
    from drone_rl import plots

    monkeypatch.setattr(plots, "korean_font", lambda: None)
    with pytest.raises(pytest.skip.Exception):
        _korean_font_or_skip()
