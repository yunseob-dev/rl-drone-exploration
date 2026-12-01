"""mapgen.generate_with_doors: docs/dev/04-test-plan.md, mapgen 1-4 and invariant 3."""
import hashlib

import numpy as np
import pytest

from drone_rl import mapgen
from drone_rl.core import FREE, WALL

# sha256 of generate() plans (grid bytes + (start, goal)) for mapgen stages 1-3, seeds 0-49, computed on the
# unmodified copy (commit 4e65bf3) before generate_with_doors and the record arguments were added.
PLAN_HASH = "8d80840f5ac27fd5caffc5349ae7548358dd3757bc953fec69f74335003207df"


def _plans():
    for k in (1, 2, 3):
        s = mapgen.stage(k)
        for seed in range(50):
            yield s, seed


def test_generate_hash_unchanged():
    h = hashlib.sha256()
    for s, seed in _plans():
        inst = mapgen.generate(s["size"], seed, **s["gen"])
        h.update(np.ascontiguousarray(inst.grid).tobytes())
        h.update(repr((inst.start, inst.goal)).encode())
    assert h.hexdigest() == PLAN_HASH


def test_with_doors_same_plan():
    for s, seed in _plans():
        a = mapgen.generate(s["size"], seed, **s["gen"])
        b, doors = mapgen.generate_with_doors(s["size"], seed, **s["gen"])
        assert np.array_equal(a.grid, b.grid) and a.start == b.start and a.goal == b.goal and a.params == b.params
        assert doors.shape == a.grid.shape and doors.dtype == bool


def _closed(grid, doors, y, x):
    n = grid.shape[0]
    return not (0 <= y < n and 0 <= x < n) or grid[y, x] == WALL or doors[y, x]


def test_doors_free_and_on_wall_lines():
    for s, seed in _plans():
        inst, doors = mapgen.generate_with_doors(s["size"], seed, **s["gen"])
        g = inst.grid
        assert (g[doors] == FREE).all()
        for y, x in np.argwhere(doors).tolist():
            along_y = _closed(g, doors, y - 1, x) and _closed(g, doors, y + 1, x)
            along_x = _closed(g, doors, y, x - 1) and _closed(g, doors, y, x + 1)
            assert along_y or along_x, (s["stage"], seed, y, x)


def _components(free):
    seen = np.zeros_like(free)
    n = 0
    for y, x in np.argwhere(free).tolist():
        if not seen[y, x]:
            n += 1
            seen |= mapgen.bfs_distances(np.where(free, FREE, WALL).astype(np.uint8), (y, x)) >= 0
    return n


def test_blocking_doors_separates_rooms():
    checked = 0
    for s, seed in _plans():
        inst, doors = mapgen.generate_with_doors(s["size"], seed, **s["gen"])
        if not doors.any():
            continue  # a single room
        free = (inst.grid == FREE) & ~doors
        assert _components(free) >= 2
        checked += 1
    assert checked > 50


def test_record_default_is_none():
    import inspect

    assert inspect.signature(mapgen._divide).parameters["record"].default is None
    assert inspect.signature(mapgen._cut_doors).parameters["record"].default is None


@pytest.mark.parametrize("k", [2, 3])
def test_doors_reproducible(k):
    s = mapgen.stage(k)
    a = mapgen.generate_with_doors(s["size"], 7, **s["gen"])[1]
    b = mapgen.generate_with_doors(s["size"], 7, **s["gen"])[1]
    assert np.array_equal(a, b)
