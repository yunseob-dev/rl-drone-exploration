"""homing.py: docs/dev/04-test-plan.md, homing 1-4 and invariant 8."""
import numpy as np

from drone_rl import contract as c
from drone_rl.homing import HomeField, dist_field


def _bfs(known, src):
    return c.bfs_distances3(c.passable(known), src)


def test_dist_field_matches_bfs():
    rng = np.random.default_rng(0)
    for _ in range(30):
        known = rng.choice([c.K_UNKNOWN, c.K_FREE, c.K_BLOCKED], size=(4, 10, 10), p=[0.2, 0.6, 0.2]).astype(np.uint8)
        src = tuple(int(v) for v in rng.integers(0, (4, 10, 10)))
        assert (dist_field(known, src) == _bfs(known, src)).all()


def test_incremental_matches_bfs_every_step():
    rng = np.random.default_rng(1)
    for _ in range(20):
        truth = (rng.random((4, 10, 10)) < 0.25).astype(np.uint8)
        start = (0, 0, 0)
        truth[start] = c.FREE
        known = np.zeros(truth.shape, dtype=np.uint8)
        known[start] = c.K_FREE
        hf = HomeField()
        hf.reset(known, start)
        hidden = np.argwhere(known == c.K_UNKNOWN)
        rng.shuffle(hidden)
        for batch in np.array_split(hidden, 40):
            newf = []
            for z, y, x in batch.tolist():
                known[z, y, x] = c.K_FREE if truth[z, y, x] == c.FREE else c.K_BLOCKED
                if truth[z, y, x] == c.FREE:
                    newf.append((z, y, x))
            hf.update(known, np.array(newf, dtype=int).reshape(-1, 3))
            assert (hf.dist == _bfs(known, start)).all()


def test_shortcut_shrinks_existing_distances():
    # U-shaped corridor: start (0,0,0) -> down column x=0 -> row y=2 -> up column x=2 to (0,0,2).
    known = np.full((1, 3, 3), c.K_BLOCKED, dtype=np.uint8)
    for cell in [(0, 0, 0), (0, 1, 0), (0, 2, 0), (0, 2, 1), (0, 2, 2), (0, 1, 2), (0, 0, 2)]:
        known[cell] = c.K_FREE
    hf = HomeField()
    hf.reset(known, (0, 0, 0))
    assert hf.dist[0, 0, 2] == 6
    known[0, 0, 1] = c.K_FREE
    hf.update(known, np.array([[0, 0, 1]]))
    assert hf.dist[0, 0, 1] == 1 and hf.dist[0, 0, 2] == 2 and hf.dist[0, 1, 2] == 3
    assert (hf.dist == _bfs(known, (0, 0, 0))).all()


def test_disconnected_free_is_minus_one_then_joins():
    known = np.zeros((1, 1, 6), dtype=np.uint8)
    known[0, 0, 0] = known[0, 0, 1] = c.K_FREE
    known[0, 0, 3] = known[0, 0, 4] = known[0, 0, 5] = c.K_FREE  # a blob not yet joined
    hf = HomeField()
    hf.reset(known, (0, 0, 0))
    assert hf.dist[0, 0, 3] == -1 and hf.dist[0, 0, 5] == -1
    known[0, 0, 2] = c.K_FREE
    hf.update(known, np.array([[0, 0, 2]]))
    assert hf.dist[0, 0].tolist() == [0, 1, 2, 3, 4, 5]
