"""sensor.py: docs/dev/04-test-plan.md, sensor 1-10 and invariant 4."""
from itertools import permutations

import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl.sensor import RayTable, blockers, ray_table, reveal, visible


def _ref_visible(grid, pos, radius):
    """Cell by cell from the reference definition (blockers)."""
    out = []
    d, h, w = grid.shape
    for off in ray_table(radius).offsets.tolist():
        t = (pos[0] + off[0], pos[1] + off[1], pos[2] + off[2])
        if not (0 <= t[0] < d and 0 <= t[1] < h and 0 <= t[2] < w):
            continue
        if all(grid[pos[0] + b[0], pos[1] + b[1], pos[2] + b[2]] == c.FREE for b in _BL[tuple(off)]):
            out.append(t)
    return sorted(out)


_BL = {tuple(o): blockers(o) for o in ray_table(c.SENSOR_RADIUS).offsets.tolist()}


def _random_grid(rng, shape=(6, 14, 14), p=0.3):
    g = (rng.random(shape) < p).astype(np.uint8)
    pos = tuple(int(rng.integers(n)) for n in shape)
    g[pos] = c.FREE
    return g, pos


def test_blockers_examples():
    assert blockers((0, 0, 1)) == []
    assert blockers((0, 0, 2)) == [(0, 0, 1)]
    assert blockers((0, 1, 1)) == [(0, 0, 1), (0, 1, 0)]
    assert blockers((0, 1, 2)) == [(0, 0, 1), (0, 1, 1)]
    assert blockers((1, 1, 1)) == [(0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0)]


def test_blockers_symmetry():
    rng = np.random.default_rng(0)
    for _ in range(60):
        o = tuple(int(v) for v in rng.integers(-6, 7, size=3))
        base = set(blockers(o))
        assert set(blockers(tuple(-v for v in o))) == {tuple(-v for v in b) for b in base}
        for perm in permutations(range(3)):
            po = tuple(o[i] for i in perm)
            assert set(blockers(po)) == {tuple(b[i] for i in perm) for b in base}


def test_ray_table_radius6_shape():
    t = ray_table(6)
    assert isinstance(t, RayTable) and t.radius == 6
    assert t.offsets.shape == (925, 3) and t.offsets.dtype == np.int32
    assert t.pair_target.shape == (6978,) and t.pair_target.dtype == np.int32
    assert t.pair_blocker.shape == (6978, 3) and t.pair_blocker.dtype == np.int32
    assert (0, 0, 0) in set(map(tuple, t.offsets.tolist()))
    assert t.offsets.tolist() == sorted(t.offsets.tolist())
    assert not t.offsets.flags.writeable and not t.pair_target.flags.writeable
    assert ray_table(6) is t


@pytest.mark.parametrize("r", [4, 8])
def test_ray_table_other_radii(r):
    t = ray_table(r)
    assert ((t.offsets.astype(int) ** 2).sum(axis=1) <= r * r).all()
    span = range(-r, r + 1)
    assert len(t.offsets) == sum(1 for a in span for b in span for e in span if a * a + b * b + e * e <= r * r)


def test_visible_matches_reference():
    rng = np.random.default_rng(1)
    t = ray_table(c.SENSOR_RADIUS)
    for _ in range(100):
        g, pos = _random_grid(rng)
        got = sorted(map(tuple, visible(g, pos, t).tolist()))
        assert got == _ref_visible(g, pos, c.SENSOR_RADIUS)


def test_visible_free_cells_are_connected():
    rng = np.random.default_rng(2)
    t = ray_table(c.SENSOR_RADIUS)
    for _ in range(100):
        g, pos = _random_grid(rng, p=0.4)
        reach = c.bfs_distances3(g, pos) >= 0
        for z, y, x in visible(g, pos, t).tolist():
            if g[z, y, x] == c.FREE:
                assert reach[z, y, x]


def test_empty_room_and_wall():
    t = ray_table(c.SENSOR_RADIUS)
    g = np.zeros((6, 15, 15), dtype=np.uint8)
    pos = (2, 7, 7)
    vis = set(map(tuple, visible(g, pos, t).tolist()))
    expect = {(pos[0] + a, pos[1] + b, pos[2] + e) for a, b, e in t.offsets.tolist()
              if 0 <= pos[0] + a < 6}
    assert vis == expect
    g[:, :, 9] = c.WALL  # a full wall at x = 9
    vis = set(map(tuple, visible(g, pos, t).tolist()))
    assert all(x <= 9 for _, _, x in vis)
    assert (2, 7, 9) in vis and (2, 7, 10) not in vis


def test_no_view_through_diagonal_gap():
    t = ray_table(c.SENSOR_RADIUS)
    g = np.zeros((1, 4, 4), dtype=np.uint8)
    g[0, 0, 1] = g[0, 1, 0] = c.WALL
    vis = set(map(tuple, visible(g, (0, 0, 0), t).tolist()))
    assert (0, 1, 1) not in vis and (0, 2, 2) not in vis
    assert (0, 0, 1) in vis and (0, 1, 0) in vis


def test_edges_stay_inside():
    t = ray_table(c.SENSOR_RADIUS)
    g = np.zeros((3, 5, 5), dtype=np.uint8)
    for pos in [(0, 0, 0), (2, 4, 4), (1, 0, 4)]:
        v = visible(g, pos, t)
        assert ((v >= 0) & (v < np.array(g.shape))).all()
        assert len(v) == len({tuple(r) for r in v.tolist()})
        assert tuple(pos) in set(map(tuple, v.tolist()))


def test_reveal_only_new_cells():
    rng = np.random.default_rng(3)
    t = ray_table(c.SENSOR_RADIUS)
    g, pos = _random_grid(rng, shape=(4, 12, 12))
    known = np.zeros(g.shape, dtype=np.uint8)
    rs = np.full(g.shape, -1, dtype=np.int32)
    new = reveal(g, known, rs, pos, 0, t)
    assert sorted(map(tuple, new.tolist())) == sorted(map(tuple, np.argwhere(known == c.K_FREE).tolist()))
    assert ((known == c.K_FREE) <= (g == c.FREE)).all() and ((known == c.K_BLOCKED) <= (g == c.WALL)).all()
    before_k, before_r = known.copy(), rs.copy()
    free = np.argwhere(g == c.FREE)
    pos2 = tuple(int(v) for v in free[len(free) // 2])
    new2 = reveal(g, known, rs, pos2, 5, t)
    seen = before_k != c.K_UNKNOWN
    assert (known[seen] == before_k[seen]).all() and (rs[seen] == before_r[seen]).all()
    newly = (before_k == c.K_UNKNOWN) & (known == c.K_FREE)
    assert sorted(map(tuple, new2.tolist())) == sorted(map(tuple, np.argwhere(newly).tolist()))
    assert (rs[(before_k == c.K_UNKNOWN) & (known != c.K_UNKNOWN)] == 5).all()
