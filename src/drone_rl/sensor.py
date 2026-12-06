"""Line-of-sight sensor: a LiDAR-like visibility computation on the voxel grid (simulated, not a real sensor).

Contract: docs/dev/02-contracts.md, section 5. A target cell t is visible from the drone cell p when every cell
whose closed unit cube touches the segment between the two centres (p and t excluded) is free in the true grid.
Targets lie within Euclidean radius R and inside the building. The occlusion pairs are computed once per radius
with exact integer arithmetic (ray_table); each step only gathers the blocker cells and reduces per target.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod

import numpy as np

from .contract import FREE, K_BLOCKED, K_FREE, K_UNKNOWN, SENSOR_RADIUS, Cell3

__all__ = ["RayTable", "blockers", "ray_table", "reveal", "visible"]


def blockers(offset) -> list[Cell3]:
    """Offsets of the cells whose closed cube touches the segment from the origin to `offset` (ends excluded).

    Exact: the segment is t * offset, t in [0, 1]. On an axis with o != 0, the cell coordinate c is touched for
    t in [(2c - 1) / 2o, (2c + 1) / 2o]; on an axis with o == 0 only c == 0 is. Every bound is scaled by the common
    denominator 2 * prod(|o_i| != 0) so the comparison runs on integers. Sorted lexicographically by (dz, dy, dx).
    """
    o = np.array([int(v) for v in offset], dtype=np.int64)
    if not o.any():
        return []
    nz = [abs(int(v)) for v in o if v != 0]
    den = 2 * prod(nz)
    rng_axes = [np.arange(min(0, v) - 1, max(0, v) + 2) if v != 0 else np.array([0]) for v in o]
    cz, cy, cx = np.meshgrid(*rng_axes, indexing="ij")
    cells = np.stack([cz.ravel(), cy.ravel(), cx.ravel()], axis=1).astype(np.int64)
    lo = np.zeros(len(cells), dtype=np.int64)
    hi = np.full(len(cells), den, dtype=np.int64)
    for i in range(3):
        v = int(o[i])
        if v == 0:
            continue
        scale = den // (2 * abs(v))  # integer
        a = (2 * cells[:, i] - 1) * scale
        b = (2 * cells[:, i] + 1) * scale
        if v < 0:
            a, b = -b, -a
        lo = np.maximum(lo, a)
        hi = np.minimum(hi, b)
    hit = lo <= hi
    out = [tuple(int(x) for x in c) for c in cells[hit]]
    end = tuple(int(x) for x in o)
    return sorted(c for c in out if c != (0, 0, 0) and c != end)


@dataclass(frozen=True)
class RayTable:
    """Every offset within `radius` and its occluding cells, flattened to (target, blocker) pairs. Read-only."""

    radius: int
    offsets: np.ndarray  # (N, 3) int32, lexicographic, origin included
    pair_target: np.ndarray  # (Q,) int32, row of `offsets`
    pair_blocker: np.ndarray  # (Q, 3) int32, offset of the occluding cell


@lru_cache(maxsize=None)
def ray_table(radius: int = SENSOR_RADIUS) -> RayTable:
    """The occlusion table for one radius. Built once per radius."""
    r = int(radius)
    if r < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    span = np.arange(-r, r + 1)
    offs = [(dz, dy, dx) for dz in span for dy in span for dx in span if dz * dz + dy * dy + dx * dx <= r * r]
    offs.sort()
    targets, blocks = [], []
    for i, off in enumerate(offs):
        for b in blockers(off):
            targets.append(i)
            blocks.append(b)
    offsets = np.array(offs, dtype=np.int32).reshape(-1, 3)
    pair_target = np.array(targets, dtype=np.int32)
    pair_blocker = np.array(blocks, dtype=np.int32).reshape(-1, 3)
    for a in (offsets, pair_target, pair_blocker):
        a.setflags(write=False)
    return RayTable(r, offsets, pair_target, pair_blocker)


# --- Fast path. The true grid is padded with WALL by the radius once per read-only (grid, radius); the padded copy makes
# bounds checks unnecessary when gathering blockers (blockers of an in-building target are always inside the
# building, so the padding value never decides visibility).

_PAD_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_PAD_CACHE_MAX = 16


def _padded(grid: np.ndarray, r: int) -> np.ndarray:
    if not isinstance(grid, np.ndarray) or grid.flags.writeable:  # only read-only grids (Building.grid) are cached
        return np.pad(np.asarray(grid) != FREE, r, mode="constant", constant_values=True)
    key = (id(grid), r)
    hit = _PAD_CACHE.get(key)
    if hit is not None and hit[0] is grid:
        return hit[1]
    padded = np.pad(np.asarray(grid) != FREE, r, mode="constant", constant_values=True)  # True = blocked
    if len(_PAD_CACHE) >= _PAD_CACHE_MAX:
        _PAD_CACHE.pop(next(iter(_PAD_CACHE)))
    _PAD_CACHE[key] = (grid, padded)  # keeps `grid` alive, so its id cannot be reused while cached
    return padded


@lru_cache(maxsize=64)
def _flat_blockers(r: int, padded_shape: tuple[int, int, int]) -> np.ndarray:
    t = ray_table(r)
    s1 = padded_shape[2]
    s0 = padded_shape[1] * s1
    return (t.pair_blocker[:, 0].astype(np.int64) * s0 + t.pair_blocker[:, 1] * s1 + t.pair_blocker[:, 2])


def visible(grid: np.ndarray, pos, table: RayTable) -> np.ndarray:
    """(M, 3) int coordinates of the cells visible from `pos` in the FREE / WALL `grid` (pos included, inside only)."""
    r = table.radius
    padded = _padded(grid, r)
    pz, py, px = int(pos[0]), int(pos[1]), int(pos[2])
    centre = (pz + r) * padded.shape[1] * padded.shape[2] + (py + r) * padded.shape[2] + (px + r)
    blocked_pair = padded.ravel()[centre + _flat_blockers(r, padded.shape)]
    hidden = np.bincount(table.pair_target, weights=blocked_pair, minlength=len(table.offsets)) > 0
    cells = table.offsets + np.array((pz, py, px), dtype=np.int32)
    shape = np.asarray(grid).shape
    inside = ((cells >= 0) & (cells < np.array(shape, dtype=np.int32))).all(axis=1)
    return cells[inside & ~hidden]


def reveal(grid: np.ndarray, known: np.ndarray, reveal_step: np.ndarray, pos, step: int,
           table: RayTable) -> np.ndarray:
    """Sense from `pos`: writes newly seen cells into `known` / `reveal_step` in place.

    Returns the (M, 3) int coordinates of the cells that became K_FREE at this call; M is the reward's n.
    """
    vis = visible(grid, pos, table)
    z, y, x = vis[:, 0], vis[:, 1], vis[:, 2]
    new = known[z, y, x] == K_UNKNOWN
    z, y, x = z[new], y[new], x[new]
    free = np.asarray(grid)[z, y, x] == FREE
    known[z, y, x] = np.where(free, K_FREE, K_BLOCKED)
    reveal_step[z, y, x] = step
    return vis[new][free]

