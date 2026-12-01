"""Return distance: moves from the start over cells the drone knows to be free.

Contract: docs/dev/02-contracts.md, section 4. dist_field equals mapgen3d.bfs_distances3(passable(known), src);
HomeField keeps that field up to date incrementally: new free cells only add edges, so distances only shrink
(-1 is treated as infinity) and a relaxation started from the new cells reaches every changed cell.
"""
from __future__ import annotations

import heapq

import numpy as np

from .contract import DIRS3, K_FREE, Cell3

__all__ = ["HomeField", "dist_field"]


def dist_field(known: np.ndarray, src: Cell3) -> np.ndarray:
    """Full BFS over K_FREE cells from `src` (vectorised by layers). -1 for unreachable and non-free cells."""
    free = np.asarray(known) == K_FREE
    dist = np.full(free.shape, -1, dtype=np.int32)
    src = (int(src[0]), int(src[1]), int(src[2]))
    if not free[src]:
        return dist
    dist[src] = 0
    front = np.zeros_like(free)
    front[src] = True
    todo = free.copy()
    todo[src] = False
    k = 0
    while front.any():
        k += 1
        grown = np.zeros_like(front)
        grown[1:] |= front[:-1]
        grown[:-1] |= front[1:]
        grown[:, 1:] |= front[:, :-1]
        grown[:, :-1] |= front[:, 1:]
        grown[:, :, 1:] |= front[:, :, :-1]
        grown[:, :, :-1] |= front[:, :, 1:]
        grown &= todo
        dist[grown] = k
        todo &= ~grown
        front = grown
    return dist


class HomeField:
    """dist_field kept up to date as the map grows. `dist` is the (D, H, W) int32 field; do not write to it."""

    def __init__(self):
        self.dist: np.ndarray | None = None
        self.start: Cell3 | None = None

    def reset(self, known: np.ndarray, start: Cell3) -> None:
        self.start = (int(start[0]), int(start[1]), int(start[2]))
        self.dist = dist_field(known, self.start)

    def update(self, known: np.ndarray, new_free_cells: np.ndarray) -> None:
        """Account for the cells that just became K_FREE ((M, 3) int). Only distances that shrink are rewritten."""
        cells = np.asarray(new_free_cells).reshape(-1, 3)
        if len(cells) == 0:
            return
        dist = self.dist
        d_, h, w = dist.shape
        heap: list[tuple[int, int, int, int]] = []
        for z, y, x in cells.tolist():
            best = -1
            for sz, sy, sx in DIRS3:
                nz, ny, nx = z + sz, y + sy, x + sx
                if 0 <= nz < d_ and 0 <= ny < h and 0 <= nx < w:
                    v = int(dist[nz, ny, nx])
                    if v >= 0 and (best < 0 or v + 1 < best):
                        best = v + 1
            if (z, y, x) == self.start:
                best = 0
            if best >= 0:
                cur = int(dist[z, y, x])
                if cur < 0 or best < cur:
                    dist[z, y, x] = best
                    heapq.heappush(heap, (best, z, y, x))
        while heap:
            d, z, y, x = heapq.heappop(heap)
            if d != dist[z, y, x]:
                continue
            nd = d + 1
            for sz, sy, sx in DIRS3:
                nz, ny, nx = z + sz, y + sy, x + sx
                if 0 <= nz < d_ and 0 <= ny < h and 0 <= nx < w and known[nz, ny, nx] == K_FREE:
                    cur = dist[nz, ny, nx]
                    if cur < 0 or nd < cur:
                        dist[nz, ny, nx] = nd
                        heapq.heappush(heap, (nd, nz, ny, nx))
