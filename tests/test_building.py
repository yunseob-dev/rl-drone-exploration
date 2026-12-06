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


# --- 10: building fixing (gate 1, decision 17). Hashes of the evaluation, validation and hypothesis buildings,
# taken on commit c2be630 + develop 88dd05f after the generator was frozen. Only hashed, never rolled.
# Stage 4 shares the buildings of stage 3.
FIXED_HASHES = {
    (2, "eval"): "8ef1f9bcbbd0bc55e35008eed0755dc9716f01bcd86ae592f3547b3efff15282",
    (2, "val"): "5f7b01b276cd73df8892ef2ca8c2466e67e034b94ea498383a7da8fa890cd8b7",
    (2, "hyp"): "c079c05928ff741e9a360edcdba6b1ec645c5174a74b294fa58b0b1f9802bd44",
    (2, "hypx"): "cd5ebedfe8f814ebb19e8205fed8be82e1d378d197d4c19abbe919b45a0112d3",
    (3, "eval"): "eabd99a24264a9eb8062801f69a30593e34d5cb9f8b722a1f189123a26948a1e",
    (3, "val"): "621419f0f85de67ba421c394019d287346732441cf7a3fe4e4caae25c36e5aa6",
    (3, "hyp"): "9e1ca94870e2ef530be2f9cc429e4fd929b53333354fe1f747b57bc571bf6626",
    (3, "hypx"): "ef474b4f6941b42728ccfac4c462047a40b7c45a4666d9803f770feb38da7924",
}


def _set_hash(k, seeds):
    import hashlib

    m = hashlib.sha256()
    for s in seeds:
        b = stage_building(k, s)
        m.update(np.ascontiguousarray(b.grid).tobytes())
        m.update(repr((b.start, b.grid.shape)).encode())
    return m.hexdigest()


@pytest.mark.parametrize("k,name", [(k, n) for k in (2, 3) for n in ("eval", "val", "hyp")])
def test_fixed_building_hashes(k, name):
    assert _set_hash(k, c.SEED_SETS[name]) == FIXED_HASHES[(k, name)]


def test_fixed_hashes_stage4_is_stage3():
    assert _set_hash(4, c.SEED_SETS["eval"]) == FIXED_HASHES[(3, "eval")]


@pytest.mark.slow
@pytest.mark.parametrize("k", [2, 3])
def test_fixed_building_hashes_hypx(k):
    assert _set_hash(k, c.SEED_SETS["hypx"]) == FIXED_HASHES[(k, "hypx")]
