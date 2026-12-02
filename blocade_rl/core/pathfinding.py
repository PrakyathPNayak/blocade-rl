"""Connectivity and shortest-path primitives.

Two complementary engines live here:

* A preallocated array BFS with an epoch stamp (no per-call zeroing) used for
  exact shortest paths, path-edge extraction and observation distance maps.
  The 81-node work arrays are plain Python lists because scalar list indexing
  is much faster than scalar NumPy indexing in the inner loop.
* A Python-int bitboard flood fill used by the wall legality fast path.  The
  flood fill composes the board's open-edge masks once per turn and each
  candidate wall only clears up to four bits before a handful of big-int
  shifts.  This avoids a full BFS for the vast majority of candidate walls.
"""

from __future__ import annotations

import numpy as np

from .constants import (
    ALL_TILES_MASK,
    BOARD_SIZE,
    EDGE_CODE_OFFSET_H,
    H_BELOW_BITS,
    H_CELL_BITS,
    NOT_COL0,
    NOT_COL8,
    ROW_MASKS,
    V_LEFT_BITS,
    V_RIGHT_BITS,
)

_EPOCH_LIMIT = 2**31 - 1


def edge_code(a: int, b: int) -> int:
    """Return the undirected edge code for two adjacent tile indices."""
    if b == a - BOARD_SIZE:        # north
        return b
    if b == a + BOARD_SIZE:        # south
        return a
    if b == a + 1:                 # east
        r, c = divmod(a, BOARD_SIZE)
        return EDGE_CODE_OFFSET_H + r * (BOARD_SIZE - 1) + c
    if b == a - 1:                 # west
        r, c = divmod(b, BOARD_SIZE)
        return EDGE_CODE_OFFSET_H + r * (BOARD_SIZE - 1) + c
    raise ValueError(f"tiles {a} and {b} are not orthogonally adjacent")


def path_edge_mask(path: list[int] | None) -> np.ndarray:
    """Boolean mask of the 144 edge codes traversed by ``path``."""
    mask = np.zeros(144, dtype=bool)
    if path:
        for a, b in zip(path, path[1:]):
            mask[edge_code(a, b)] = True
    return mask


class Pathfinder:
    """Reusable BFS workspace plus bitboard flood fill."""

    __slots__ = ("_queue", "_visited", "_dist", "_prev", "_stamp")

    def __init__(self) -> None:
        self._queue = [0] * 81
        self._visited = [0] * 81
        self._dist = [0] * 81
        self._prev = [-1] * 81
        self._stamp = 0

    # ------------------------------------------------------------------
    # Epoch management
    # ------------------------------------------------------------------
    def _new_stamp(self) -> int:
        self._stamp += 1
        if self._stamp >= _EPOCH_LIMIT:
            self._visited = [0] * 81
            self._stamp = 1
        return self._stamp

    # ------------------------------------------------------------------
    # Exact BFS
    # ------------------------------------------------------------------
    def shortest_path(
        self,
        h_walls: np.ndarray,
        v_walls: np.ndarray,
        start: int,
        goal_row: int,
    ) -> list[int] | None:
        """BFS from ``start`` to any tile in ``goal_row``.

        Returns the list of tile indices (including both endpoints) or ``None``
        when the goal row is unreachable.
        """
        stamp = self._new_stamp()
        visited = self._visited
        dist = self._dist
        prev = self._prev
        queue = self._queue
        # Python-list indexing is substantially faster than scalar NumPy
        # indexing inside the BFS inner loop.
        h = h_walls.tolist()
        v = v_walls.tolist()

        visited[start] = stamp
        dist[start] = 0
        prev[start] = -1
        queue[0] = start
        head, tail = 0, 1
        end = -1

        while head < tail:
            cur = queue[head]
            head += 1
            r = cur // BOARD_SIZE
            c = cur - r * BOARD_SIZE
            if r == goal_row:
                end = cur
                break
            nd = dist[cur] + 1

            if r > 0:
                hrow = h[r - 1]
                if (c == BOARD_SIZE - 1 or not hrow[c]) and (c == 0 or not hrow[c - 1]):
                    nb = cur - BOARD_SIZE
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        prev[nb] = cur
                        queue[tail] = nb
                        tail += 1
            if r < BOARD_SIZE - 1:
                hrow = h[r]
                if (c == BOARD_SIZE - 1 or not hrow[c]) and (c == 0 or not hrow[c - 1]):
                    nb = cur + BOARD_SIZE
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        prev[nb] = cur
                        queue[tail] = nb
                        tail += 1
            if c > 0:
                if ((r == BOARD_SIZE - 1 or not v[r][c - 1])
                        and (r == 0 or not v[r - 1][c - 1])):
                    nb = cur - 1
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        prev[nb] = cur
                        queue[tail] = nb
                        tail += 1
            if c < BOARD_SIZE - 1:
                if ((r == BOARD_SIZE - 1 or not v[r][c])
                        and (r == 0 or not v[r - 1][c])):
                    nb = cur + 1
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        prev[nb] = cur
                        queue[tail] = nb
                        tail += 1

        if end < 0:
            return None
        path: list[int] = []
        cur = end
        while cur != -1:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path

    def shortest_distance(
        self,
        h_walls: np.ndarray,
        v_walls: np.ndarray,
        start: int,
        goal_row: int,
    ) -> int:
        """Length in steps of the shortest path, or ``-1`` if unreachable."""
        path = self.shortest_path(h_walls, v_walls, start, goal_row)
        return -1 if path is None else len(path) - 1

    def distance_to_row(
        self,
        h_walls: np.ndarray,
        v_walls: np.ndarray,
        goal_row: int,
    ) -> np.ndarray:
        """Distance from *every* tile to the goal row.

        Multi-source BFS seeded with all nine tiles of ``goal_row``.  Returns an
        ``int16[81]`` array with ``-1`` for unreachable tiles.
        """
        stamp = self._new_stamp()
        visited = self._visited
        dist = self._dist
        queue = self._queue
        h = h_walls.tolist()
        v = v_walls.tolist()

        base = goal_row * BOARD_SIZE
        for c in range(BOARD_SIZE):
            idx = base + c
            visited[idx] = stamp
            dist[idx] = 0
            queue[c] = idx
        head, tail = 0, BOARD_SIZE

        while head < tail:
            cur = queue[head]
            head += 1
            r = cur // BOARD_SIZE
            c = cur - r * BOARD_SIZE
            nd = dist[cur] + 1

            if r > 0:
                hrow = h[r - 1]
                if (c == BOARD_SIZE - 1 or not hrow[c]) and (c == 0 or not hrow[c - 1]):
                    nb = cur - BOARD_SIZE
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        queue[tail] = nb
                        tail += 1
            if r < BOARD_SIZE - 1:
                hrow = h[r]
                if (c == BOARD_SIZE - 1 or not hrow[c]) and (c == 0 or not hrow[c - 1]):
                    nb = cur + BOARD_SIZE
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        queue[tail] = nb
                        tail += 1
            if c > 0:
                if ((r == BOARD_SIZE - 1 or not v[r][c - 1])
                        and (r == 0 or not v[r - 1][c - 1])):
                    nb = cur - 1
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        queue[tail] = nb
                        tail += 1
            if c < BOARD_SIZE - 1:
                if ((r == BOARD_SIZE - 1 or not v[r][c])
                        and (r == 0 or not v[r - 1][c])):
                    nb = cur + 1
                    if visited[nb] != stamp:
                        visited[nb] = stamp
                        dist[nb] = nd
                        queue[tail] = nb
                        tail += 1

        out = np.empty(81, dtype=np.int16)
        for i in range(81):
            out[i] = dist[i] if visited[i] == stamp else -1
        return out

    # ------------------------------------------------------------------
    # Bitboard flood fill (wall legality fast path)
    # ------------------------------------------------------------------
    @staticmethod
    def wall_masks(h_walls: np.ndarray, v_walls: np.ndarray):
        """Compose the four open-edge destination masks for the current board.

        The masks describe which destination tiles may be entered when moving
        in each direction: ``(from_south, from_north, from_west, from_east)``.
        Board edges are enforced by the source masks in ``reachable_masks``.
        """
        can_s = ALL_TILES_MASK     # moving north: enter from the south
        can_n = ALL_TILES_MASK     # moving south: enter from the north
        can_w = ALL_TILES_MASK     # moving east: enter from the west
        can_e = ALL_TILES_MASK     # moving west: enter from the east

        for wr, wc in zip(*np.nonzero(h_walls)):
            wr = int(wr)
            wc = int(wc)
            can_s &= ~H_CELL_BITS[wr][wc]
            can_n &= ~H_BELOW_BITS[wr][wc]
        for wr, wc in zip(*np.nonzero(v_walls)):
            wr = int(wr)
            wc = int(wc)
            can_w &= ~V_RIGHT_BITS[wr][wc]
            can_e &= ~V_LEFT_BITS[wr][wc]
        return can_s, can_n, can_w, can_e

    @staticmethod
    def reachable_masks(
        masks,
        start: int,
        goal_row: int,
        extra_wall: tuple[int, int, int] | None = None,
    ) -> bool:
        """Flood fill from ``start`` to ``goal_row``.

        ``extra_wall`` is ``(orientation, wr, wc)`` with orientation 0 = H and
        1 = V.  It is applied to the masks without touching the board arrays.
        """
        can_s, can_n, can_w, can_e = masks
        if extra_wall is not None:
            orientation, wr, wc = extra_wall
            if orientation == 0:
                can_s &= ~H_CELL_BITS[wr][wc]
                can_n &= ~H_BELOW_BITS[wr][wc]
            else:
                can_w &= ~V_RIGHT_BITS[wr][wc]
                can_e &= ~V_LEFT_BITS[wr][wc]

        goal = ROW_MASKS[goal_row]
        visited = 1 << start
        if visited & goal:
            return True
        frontier = visited

        while True:
            new = ((frontier >> BOARD_SIZE) & can_s) \
                | ((frontier << BOARD_SIZE) & can_n) \
                | (((frontier & NOT_COL8) << 1) & can_w) \
                | (((frontier & NOT_COL0) >> 1) & can_e)
            new &= ~visited
            if not new:
                return False
            visited |= new
            if visited & goal:
                return True
            frontier = new

    def reachable(
        self,
        h_walls: np.ndarray,
        v_walls: np.ndarray,
        start: int,
        goal_row: int,
        extra_wall: tuple[int, int, int] | None = None,
    ) -> bool:
        """Convenience wrapper that composes masks then flood fills."""
        masks = self.wall_masks(h_walls, v_walls)
        return self.reachable_masks(masks, start, goal_row, extra_wall)


__all__ = ["Pathfinder", "edge_code", "path_edge_mask"]
