"""record.py (dev3). docs/dev/04-test-plan.md, render/record/plots/viewer rows 3-5 and 8."""
import imageio.v3 as iio
import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import record
from drone_rl.fake_env import FakeEnv
from drone_rl.rollout import random_policy, run_episode


@pytest.fixture(scope="module")
def traces():
    b = c.fixture_building()
    return [run_episode(FakeEnv(), random_policy(s), b, battery) for s, battery in ((1, 30), (2, 12))]


def test_known_at_grows_and_ends_at_final_map(traces):
    tr = traces[0]
    b = tr.building
    prev = None
    for t in range(len(tr.cells)):
        k = record.known_at(tr, t)
        seen = k != c.K_UNKNOWN
        if prev is not None:
            assert (seen | ~prev).all() and seen.sum() >= prev.sum()
        assert ((k == c.K_FREE) <= (b.grid == c.FREE)).all()
        assert ((k == c.K_BLOCKED) <= (b.grid == c.WALL)).all()
        prev = seen
    final = record.known_at(tr, len(tr.cells) - 1)
    want = np.full(b.grid.shape, c.K_UNKNOWN, np.uint8)
    rs = tr.reveal_step >= 0
    want[rs & (b.grid == c.FREE)] = c.K_FREE
    want[rs & (b.grid == c.WALL)] = c.K_BLOCKED
    assert (final == want).all()


def test_known_at_matches_fake_env_each_step():
    b = c.fixture_building()
    env, pol = FakeEnv(), random_policy(5)
    _, info = env.reset(options={"building": b, "battery": 15})
    knowns = [env.state().known.copy()]
    done = False
    while not done:
        a = pol({}, env.action_masks(), env.state())
        _, _, done, _, _ = env.step(a)
        if a != c.A_LAND:
            knowns.append(env.state().known.copy())
    tr = run_episode(FakeEnv(), random_policy(5), b, 15)
    assert len(knowns) == len(tr.cells)
    for t, k in enumerate(knowns):
        assert (record.known_at(tr, t) == k).all()


@pytest.mark.parametrize("view", ["top", "layers"])
def test_trace_frames_count(traces, view):
    tr = traces[0]
    frames = record.trace_frames(tr, view=view, title="nearest")
    assert len(frames) == len(tr.cells)  # steps + 1
    assert len({f.shape for f in frames}) == 1


def test_frame_lines_end_word(traces):
    for tr in traces:
        last = record.frame_lines(tr, len(tr.cells) - 1)
        assert last[-1] == ("LANDED" if tr.success else "BATTERY OUT")
        assert record.frame_lines(tr, 0)[-1] == "" or len(tr.cells) == 1
        assert record.frame_lines(tr, 0)[0].startswith("step 0  cov ")


def test_trace_frames_bad_view(traces):
    with pytest.raises(ValueError):
        record.trace_frames(traces[0], view="side")


def test_write_gif_roundtrip(traces, tmp_path):
    frames = record.trace_frames(traces[1])
    path = record.write_gif(frames, tmp_path / "a" / "x.gif", fps=5)
    back = iio.imread(path, index=None)
    assert back.shape[0] == len(frames)
    assert back.shape[1:3] == frames[0].shape[:2]


def test_write_still(traces, tmp_path):
    frame = record.trace_frames(traces[1])[-1]
    path = record.write_still(frame, tmp_path / "s.png")
    assert iio.imread(path).shape[:2] == frame.shape[:2]


def test_side_by_side_lengths_and_sizes(traces):
    a, b = traces
    assert len(a.cells) != len(b.cells)
    frames = record.side_by_side([a, b], ["policy", "nearest"], title="stage4:2000000 L0.5")
    assert len(frames) == max(len(a.cells), len(b.cells))
    assert len({f.shape for f in frames}) == 1


def test_side_by_side_needs_labels(traces):
    with pytest.raises(ValueError):
        record.side_by_side(traces, ["one"])


def test_trace_frames_marks_and_notes(traces):
    tr = traces[0]
    n = len(tr.cells)
    plain = record.trace_frames(tr)
    marked = record.trace_frames(tr, marks=[[((0, 3, 3), (230, 184, 0))]] * n, notes=["goal=cand2"] * n)
    assert len(marked) == n and marked[0].shape == plain[0].shape
    assert not np.array_equal(marked[0], plain[0])
    assert record.frame_lines(tr, 0, note="goal=cand2")[0].endswith("goal=cand2")
    with pytest.raises(ValueError):
        record.trace_frames(tr, notes=["x"])
    sbs = record.side_by_side(traces, ["a", "b"], marks=[[[]] * n, None], notes=[["n"] * n, None])
    assert len({f.shape for f in sbs}) == 1
