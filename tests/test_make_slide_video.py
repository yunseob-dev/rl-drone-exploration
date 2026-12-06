"""scripts/make_slide_video.py: slides with a subtitle band, clips played inside their rectangle."""
import sys

import imageio.v2 as iio2
import numpy as np

from drone_rl import contract as c

sys.path.insert(0, str(c.repo_root() / "scripts"))
import make_slide_video as msv  # noqa: E402

W, H, FPS = 96, 54, 10
RECT = [24, 15, 48, 24]  # slide coordinates (the slide PNG is W x H)


def _spec(tmp_path):
    (tmp_path / "png").mkdir()
    iio2.imwrite(tmp_path / "png" / "a.png", np.full((H, W, 3), 255, np.uint8))
    iio2.imwrite(tmp_path / "png" / "b.png", np.full((H, W, 3), 255, np.uint8))
    with iio2.get_writer(tmp_path / "c.mp4", fps=FPS, macro_block_size=1) as w:
        for v in (0, 100, 200):  # 0.3 s: shorter than the slide -> last frame held
            w.append_data(np.full((16, 32, 3), v, np.uint8))
    return {"resolution": [W, H], "fps": FPS, "png_dir": "png",
            "slides": [{"id": "a", "seconds": 0.5, "narration": "첫 문장. 둘째 문장입니다."},
                       {"id": "b", "seconds": 1.0, "clip": "c.mp4", "clip_rect": RECT}]}


def _clip_centre():
    lay = msv.layout(W, H)
    k = lay["scale"]
    x, y, w, h = RECT
    return round(y * k) + round(h * k) // 2, lay["ox"] + round(x * k) + round(w * k) // 2


def test_sentences_and_times():
    assert msv.sentences("가나다. 라마? 바사!  아자") == ["가나다.", "라마?", "바사!", "아자"]
    times = msv.subtitle_times("가나. 다라마바사.", 9.0)
    assert [t for t, _ in times] == [0.0, 3.0]  # 3 and 6 characters share 9 s


def test_check_finds_missing_files_and_bad_rects(tmp_path):
    spec = _spec(tmp_path)
    assert msv.check(spec, tmp_path) == []
    spec["slides"].append({"id": "x", "seconds": 1, "clip": "nope.mp4", "clip_rect": [80, 0, 32, 16]})
    assert len(msv.check(spec, tmp_path)) == 3  # png, clip, rect outside the frame


def test_frame_has_slide_on_top_and_band_below(tmp_path):
    spec = _spec(tmp_path)
    a = list(msv.slide_frames(spec["slides"][0], root=tmp_path, png_dir="png", w=W, h=H, fps=FPS))
    assert len(a) == 5
    top, _ = msv.layout(W, H)["band"]
    assert (a[0][top // 2, W // 2] == 255).all()  # slide
    assert (a[0][H - 2, W // 2] == msv.BAND_RGB).all()  # subtitle band (no font: band only)


def test_clip_pasted_scaled_then_held(tmp_path):
    spec = _spec(tmp_path)
    b = list(msv.slide_frames(spec["slides"][1], root=tmp_path, png_dir="png", w=W, h=H, fps=FPS))
    cy, cx = _clip_centre()
    inside = [int(f[cy, cx].mean()) for f in b]
    assert len(b) == 10
    assert inside[0] < 30 and abs(inside[-1] - 200) < 30  # first clip frame, then its last frame held
    assert (b[-1][2, 2] == 255).all()  # outside the rectangle stays the slide


def test_clip_start_and_speed(tmp_path):
    spec = _spec(tmp_path)
    s = dict(spec["slides"][1], clip_start=0.5, clip_speed=0.5)
    cy, cx = _clip_centre()
    b = [int(f[cy, cx].mean()) for f in msv.slide_frames(s, root=tmp_path, png_dir="png", w=W, h=H, fps=FPS)]
    assert all(v < 30 for v in b[:5])  # first clip frame until 0.5 s into the slide
    assert abs(b[7] - 100) < 30  # 0.2 s after the start at half speed -> clip time 0.1 s -> second frame
    assert abs(b[9] - 200) < 30  # 0.4 s after the start -> clip time 0.2 s -> third (last) frame


def test_render_writes_all_frames(tmp_path):
    spec = _spec(tmp_path)
    info = msv.render(spec, tmp_path / "out.mp4", root=tmp_path)
    assert info["frames"] == 15 and info["slide_ids"] == ["a", "b"]
    with iio2.get_reader(tmp_path / "out.mp4") as r:
        assert r.count_frames() == 15
