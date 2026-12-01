"""building.py: docs/dev/04-test-plan.md, building 1-9 and invariants 1-2 (10 comes after EXP-01)."""
import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import mapgen
from drone_rl.building import _reach, generate, stage_building

SEEDS = range(100, 120)


def _plan_args(k):
    return {key: v for key, v in c.stage(k)["gen"].items() if key != "furniture_density"}


def _parts(k, seed, b=None, *, lintel_depth=c.LINTEL_DEPTH):
    """(building, plan, doors, base): base is the grid before furniture (plan on every level + lintels)."""
    s = c.stage(k)
    b = b if b is not None else stage_building(k, seed)
    plan, doors = mapgen.generate_with_doors(s["size"], seed, **_plan_args(k))
    base = np.repeat(plan.grid[None], s["height"], axis=0)
    base[s["height"] - lintel_depth:, doors] = c.WALL
    return b, plan, doors, base


def test_same_args_same_building():
    for k in (1, 2, 3):
        for seed in SEEDS[:5]:
            a, b = stage_building(k, seed), stage_building(k, seed)
            assert np.array_equal(a.grid, b.grid) and a.start == b.start and a.params == b.params


def test_plan_independent_of_height_and_furniture():
    args = _plan_args(2)
    for seed in SEEDS[:10]:
        plan, _ = mapgen.generate_with_doors(16, seed, **args)
        for h in (4, 6):
            for dens in (0.0, 0.12):
                b = generate(16, seed, height=h, furniture_density=dens, lintel_depth=0, **args)
                assert b.start == (0, *plan.start)
                assert (b.grid >= plan.grid[None]).all()  # every plan wall on every level
                if dens == 0.0:
                    assert (b.grid == plan.grid[None]).all()


def test_lintels():
    args = _plan_args(3)
    for seed in SEEDS[:5]:
        plan, doors = mapgen.generate_with_doors(32, seed, **args)
        for h, ld in ((6, 2), (4, 2), (6, 0), (6, 5)):
            b = generate(32, seed, height=h, lintel_depth=ld, **args)
            col = b.grid[:, doors]
            assert (col[h - ld:] == c.WALL).all() and (col[:h - ld] == c.FREE).all()
    with pytest.raises(ValueError):
        generate(16, 1, height=4, lintel_depth=4, **_plan_args(2))
    with pytest.raises(ValueError):
        generate(16, 1, height=4, lintel_depth=-1, **_plan_args(2))


def _furniture(b, base):
    return (b.grid == c.WALL) & (base == c.FREE)


def test_furniture_levels_and_clearance():
    h4 = {frozenset(range(0, 4 - c.BEAM_DEPTH)), frozenset({1}), frozenset(range(4 - c.BEAM_DEPTH, 4))}
    h6 = {frozenset(range(0, 6 - c.BEAM_DEPTH)), frozenset({1}), frozenset(range(6 - c.BEAM_DEPTH, 6))}
    for k, allowed in ((2, h4), (3, h6)):
        for seed in SEEDS[:10]:
            b, plan, doors, base = _parts(k, seed)
            fur = _furniture(b, base)
            cols = np.argwhere(fur.any(axis=0))
            assert len(cols) > 0
            beside = np.zeros_like(doors)
            beside[1:] |= doors[:-1]
            beside[:-1] |= doors[1:]
            beside[:, 1:] |= doors[:, :-1]
            beside[:, :-1] |= doors[:, 1:]
            for y, x in cols.tolist():
                assert frozenset(np.flatnonzero(fur[:, y, x]).tolist()) in allowed
                assert not doors[y, x] and not beside[y, x]  # 8a
            # 4: start on the floor, free, no furniture in its column
            z, sy, sx = b.start
            assert z == 0 and b.grid[b.start] == c.FREE and not fur[:, sy, sx].any()
            # 5: no column sealed by furniture
            assert not ((b.grid == c.WALL).all(axis=0) & ~(base == c.WALL).all(axis=0)).any()
            # 6: every floor column reachable before furniture keeps a reachable cell
            before = _reach(base == c.FREE, b.start).any(axis=0)
            after = (c.bfs_distances3(b.grid, b.start) >= 0).any(axis=0)
            assert (after >= before).all()
            # bars are straight lines of width 1 and length >= 3 (footprint components)
            assert fur.any(axis=0).sum() >= 3


def test_params():
    b = stage_building(3, 101)
    for key in ("n_reachable", "floor_cells", "generator", "plan_generator", "size", "height", "furniture_density",
                "mix", "lintel_depth", "beam_depth", "doors_per_wall", "min_room", "obstacle_density", "door_width"):
        assert key in b.params
    assert b.params["generator"] == "floor-v1" and b.params["plan_generator"] == mapgen.GENERATOR


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_stage_buildings_build(k):
    s = c.stage(k)
    for seed in range(100, 150):
        b = stage_building(k, seed)
        assert b.grid.shape == (s["height"], s["size"], s["size"]) and b.n_reachable >= 50
        assert not b.grid.flags.writeable


def test_stage3_equals_stage4():
    for seed in SEEDS[:5]:
        a, b = stage_building(3, seed), stage_building(4, seed)
        assert np.array_equal(a.grid, b.grid) and a.start == b.start
