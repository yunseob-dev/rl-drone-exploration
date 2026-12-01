"""render.py (dev3). docs/dev/04-test-plan.md, render/record/plots/viewer rows 1-2."""
import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import render


def _all_known(b):
    return np.where(b.grid == c.FREE, c.K_FREE, c.K_BLOCKED).astype(np.uint8)


def test_draw_top_shape_and_dtype():
    b = c.fixture_building()
    known = np.zeros(b.grid.shape, np.uint8)
    img = render.draw_top(b, known, [b.start], battery=10, battery0=20)
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    assert img.shape[:2] == render.top_size(b.size, 16)


@pytest.mark.parametrize("cell_px", [4, 8, 16])
def test_draw_top_size_depends_only_on_size_and_cell_px(cell_px):
    b = c.fixture_building()
    empty = np.zeros(b.grid.shape, np.uint8)
    path = [b.start, (0, 1, 1), (0, 1, 2), (1, 1, 2)]
    a = render.draw_top(b, empty, [b.start], battery=0, battery0=5, cell_px=cell_px)
    z = render.draw_top(b, _all_known(b), path, battery=5, battery0=5, cell_px=cell_px)
    assert a.shape == z.shape == (*render.top_size(b.size, cell_px), 3)


def test_draw_layers_shape():
    b = c.fixture_building()
    img = render.draw_layers(b, _all_known(b), [b.start, (1, 1, 1)], cell_px=8)
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    assert img.shape[1] >= b.height * b.size * 8


def test_column_colours_differ():
    b = c.parse_building([["S.#", "...", "..."], ["...", "...", "..."], ["..#", "...", "..."]])
    known = np.zeros(b.grid.shape, np.uint8)
    known[:, 0, 1] = c.K_FREE      # column (0, 1): all levels revealed free
    known[:, 0, 2] = c.K_BLOCKED   # column (0, 2): all levels revealed blocked
    g = render.column_grey(b, known)
    unknown, free, blocked = int(g[2, 2]), int(g[0, 1]), int(g[0, 2])
    assert unknown == render.GREY_UNKNOWN
    assert free == render.GREY_FREE and blocked == render.GREY_BLOCKED
    assert len({unknown, free, blocked}) == 3


def test_column_colour_formula_partial():
    b = c.parse_building([["S.", ".."], ["..", ".."], ["..", ".."], ["..", ".."]])
    known = np.zeros(b.grid.shape, np.uint8)
    known[0, 0, 1] = c.K_FREE   # r = 1 of h = 4, all free
    v = 128 + (255 - 128) * 1 / 4
    assert render.column_grey(b, known)[0, 1] == round(v)


def test_caption_adds_rows():
    frame = np.zeros((20, 50, 3), np.uint8)
    out = render.caption(frame, ["step 1  cov 0.10", "LANDED"])
    assert out.shape[1] == 50 and out.shape[0] == 20 + render.caption_height(2)
    assert (out[:20] == frame).all()
    assert out[20:].any()  # some text was drawn
