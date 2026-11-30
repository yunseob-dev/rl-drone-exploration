"""The copied modules import and still produce a solvable 3D building space."""
from drone_rl import astar3d, mapgen3d


def test_stage8_space_is_generated_and_solvable():
    s = mapgen3d.stage(8)
    inst = mapgen3d.generate(s["size"], 1_000_000, depth=s["depth"], **s["gen"])
    assert inst.grid.shape == (4, 32, 32)
    r = astar3d.solve(inst.grid, inst.start, inst.goal)
    assert r.cells is not None and r.cells[0] == inst.start and r.cells[-1] == inst.goal
