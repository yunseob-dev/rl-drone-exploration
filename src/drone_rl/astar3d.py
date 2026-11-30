"""3D answer key: bend-aware A* over (cell, heading) states with 6 headings, plus length-only BFS. Owner: rlpipe-dev2.

Same cost, heuristic shape and tie rule as astar.py. On a depth-1 space the search order, and so the
returned path, is exactly the 2D one (docs/dev/00-rules.md, 높이 1칸 = 2D).
"""
from __future__ import annotations

import heapq
import time
from collections import deque

import numpy as np

from .core import BEND_COST, FREE, NO_DIR, STEP_COST, PathResult
from .core3d import DIRS3, Cell3, is_free, path_result

_OPPOSITE = (1, 0, 3, 2, 5, 4)
_AXIS = (1, 1, 2, 2, 0, 0)  # index into (dz, dy, dx) that each heading moves along
_SIGN = (-1, 1, -1, 1, 1, -1)


def _bend_lower_bound(z: int, y: int, x: int, d: int, goal: Cell3) -> int:
    """Bends no path can avoid, even in an empty space.

    k axes still to cover need k - 1 bends. With one axis left, a heading not already pointing at the
    goal along it costs one more. (With k >= 2 the 2D bound ignores the heading; kept identical so that
    a depth-1 search expands states in the 2D order.)
    """
    delta = (goal[0] - z, goal[1] - y, goal[2] - x)
    k = sum(v != 0 for v in delta)
    if k >= 2:
        return k - 1
    if k == 0 or d == NO_DIR:
        return 0
    along = delta[_AXIS[d]]
    return 0 if along != 0 and (along > 0) == (_SIGN[d] > 0) else 1


def solve(grid: np.ndarray, start: Cell3, goal: Cell3, *, bend_cost: float = BEND_COST) -> PathResult:
    """Minimise length * STEP_COST + bends * bend_cost over simple paths from start to goal.

    Ties: lower f, then higher g (farther along), then heading number, then cell (z, y, x).
    The returned PathResult is built by core3d.path_result, so its `cost` always uses core.BEND_COST.
    """
    if bend_cost < 0:
        raise ValueError(f"bend_cost must be >= 0, got {bend_cost}")
    t0 = time.perf_counter()
    start = tuple(int(v) for v in start)
    goal = tuple(int(v) for v in goal)
    if not (is_free(grid, start) and is_free(grid, goal)):
        return path_result(None, 0, (time.perf_counter() - t0) * 1e3)

    free = (np.asarray(grid) == FREE).tolist()
    d_, h_, w_ = len(free), len(free[0]), len(free[0][0])
    gz, gy, gx = goal

    def price(moves: int, bends: int) -> float:
        return moves * STEP_COST + bends * bend_cost

    def f_of(z: int, y: int, x: int, d: int, moves: int, bends: int) -> float:
        dist = abs(gz - z) + abs(gy - y) + abs(gx - x)
        return price(moves + dist, bends + _bend_lower_bound(z, y, x, d, goal))

    root = (*start, NO_DIR)
    best = {root: 0.0}
    parent: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
    heap = [(f_of(*root, 0, 0), -0.0, NO_DIR, *start, 0, 0)]
    expanded = 0
    while heap:
        _, neg_g, d, z, y, x, moves, bends = heapq.heappop(heap)
        g = -neg_g
        state = (z, y, x, d)
        if g > best[state]:
            continue  # stale entry
        expanded += 1
        if (z, y, x) == goal:
            cells = [(z, y, x)]
            while state in parent:
                state = parent[state]
                cells.append(state[:3])
            cells.reverse()
            return path_result(cells, expanded, (time.perf_counter() - t0) * 1e3)
        for nd, (sz, sy, sx) in enumerate(DIRS3):
            if d != NO_DIR and nd == _OPPOSITE[d]:
                continue  # would re-enter the cell we came from
            nz, ny, nx = z + sz, y + sy, x + sx
            if not (0 <= nz < d_ and 0 <= ny < h_ and 0 <= nx < w_ and free[nz][ny][nx]):
                continue
            nmoves, nbends = moves + 1, bends + (d != NO_DIR and nd != d)
            ng = price(nmoves, nbends)
            nxt = (nz, ny, nx, nd)
            if ng < best.get(nxt, float("inf")):
                best[nxt] = ng
                parent[nxt] = state
                heapq.heappush(heap, (f_of(nz, ny, nx, nd, nmoves, nbends), -ng, nd, nz, ny, nx, nmoves, nbends))
    return path_result(None, expanded, (time.perf_counter() - t0) * 1e3)


def shortest_length(grid: np.ndarray, start: Cell3, goal: Cell3) -> int | None:
    """Fewest moves from start to goal ignoring bends (BFS over 6 directions); None when unreachable."""
    start = tuple(int(v) for v in start)
    goal = tuple(int(v) for v in goal)
    if not (is_free(grid, start) and is_free(grid, goal)):
        return None
    free = (np.asarray(grid) == FREE).tolist()
    d_, h_, w_ = len(free), len(free[0]), len(free[0][0])
    dist = {start: 0}
    queue = deque([start])
    while queue:
        c = queue.popleft()
        if c == goal:
            return dist[c]
        for sz, sy, sx in DIRS3:
            nz, ny, nx = c[0] + sz, c[1] + sy, c[2] + sx
            if 0 <= nz < d_ and 0 <= ny < h_ and 0 <= nx < w_ and free[nz][ny][nx] and (nz, ny, nx) not in dist:
                dist[(nz, ny, nx)] = dist[c] + 1
                queue.append((nz, ny, nx))
    return None
