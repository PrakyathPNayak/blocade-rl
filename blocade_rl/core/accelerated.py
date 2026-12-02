"""Optional Numba acceleration.

The public engine falls back to pure Python/NumPy when Numba is unavailable.
When it is available these functions JIT the two hottest operations:

* ``legal_actions_accel`` - the complete 140-action mask (movement, geometry,
  shortest-path fast path and exact connectivity rejection).
* ``distance_to_row_accel`` - multi-source distance maps for observations.

Both are checked against the reference implementation in
``tests/test_accelerated.py`` for random positions.
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - import guard
    from numba import njit

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore
        if args and callable(args[0]):
            return args[0]

        def wrapper(fn):
            return fn

        return wrapper


BOARD = 9
WALLS = 8
NUM_ACTIONS = 140
H_OFFSET = 12
V_OFFSET = 76

STEP_DR = np.array([-1, 1, 0, 0], dtype=np.int8)
STEP_DC = np.array([0, 0, -1, 1], dtype=np.int8)
DIAG_DR = np.array([[0, 0], [0, 0], [-1, 1], [-1, 1]], dtype=np.int8)
DIAG_DC = np.array([[-1, 1], [-1, 1], [0, 0], [0, 0]], dtype=np.int8)
DIAG_ACTION = np.array([[8, 9], [10, 11], [8, 10], [9, 11]], dtype=np.int16)


@njit(cache=True, inline="always")
def _edge_open(h, v, r1, c1, r2, c2):
    if r1 == r2:
        c = c1 if c1 < c2 else c2
        if r1 < WALLS and v[r1, c]:
            return False
        if r1 > 0 and v[r1 - 1, c]:
            return False
        return True
    if c1 == c2:
        r = r1 if r1 < r2 else r2
        if c1 < WALLS and h[r, c1]:
            return False
        if c1 > 0 and h[r, c1 - 1]:
            return False
        return True
    return False


@njit(cache=True, inline="always")
def _edge_open_extra(h, v, r1, c1, r2, c2, orient, wr, wc):
    if not _edge_open(h, v, r1, c1, r2, c2):
        return False
    if orient == 0:
        # H wall blocks vertical edges below (wr, wc) and (wr, wc + 1).
        if r1 == r2:
            return True
        r = r1 if r1 < r2 else r2
        c = c1
        if r == wr and (c == wc or c == wc + 1):
            return False
    else:
        # V wall blocks horizontal edges right of (wr, wc) and (wr + 1, wc).
        if c1 == c2:
            return True
        r = r1
        c = c1 if c1 < c2 else c2
        if c == wc and (r == wr or r == wr + 1):
            return False
    return True


@njit(cache=True, inline="always")
def _edge_code(a, b):
    if b == a - BOARD:
        return b
    if b == a + BOARD:
        return a
    if b == a + 1:
        r = a // BOARD
        c = a - r * BOARD
        return 72 + r * (BOARD - 1) + c
    if b == a - 1:
        r = b // BOARD
        c = b - r * BOARD
        return 72 + r * (BOARD - 1) + c
    return -1


@njit(cache=True)
def _bfs_edges(h, v, start, goal_row, used, out, visited, prev, queue, stamp):
    visited[start] = stamp
    prev[start] = -1
    queue[0] = start
    head = 0
    tail = 1
    end = -1

    while head < tail:
        cur = queue[head]
        head += 1
        r = cur // BOARD
        c = cur - r * BOARD
        if r == goal_row:
            end = cur
            break

        if r > 0:
            nb = cur - BOARD
            code = _edge_code(nb, cur)
            if not used[code] and _edge_open(h, v, r, c, r - 1, c):
                if visited[nb] != stamp:
                    visited[nb] = stamp
                    prev[nb] = cur
                    queue[tail] = nb
                    tail += 1
        if r < BOARD - 1:
            nb = cur + BOARD
            code = _edge_code(cur, nb)
            if not used[code] and _edge_open(h, v, r, c, r + 1, c):
                if visited[nb] != stamp:
                    visited[nb] = stamp
                    prev[nb] = cur
                    queue[tail] = nb
                    tail += 1
        if c > 0:
            nb = cur - 1
            code = _edge_code(nb, cur)
            if not used[code] and _edge_open(h, v, r, c, r, c - 1):
                if visited[nb] != stamp:
                    visited[nb] = stamp
                    prev[nb] = cur
                    queue[tail] = nb
                    tail += 1
        if c < BOARD - 1:
            nb = cur + 1
            code = _edge_code(cur, nb)
            if not used[code] and _edge_open(h, v, r, c, r, c + 1):
                if visited[nb] != stamp:
                    visited[nb] = stamp
                    prev[nb] = cur
                    queue[tail] = nb
                    tail += 1

    if end < 0:
        return False

    cur = end
    while prev[cur] != -1:
        code = _edge_code(prev[cur], cur)
        if code >= 0:
            out[code] = True
        cur = prev[cur]
    return True


@njit(cache=True)
def _reachable_extra(h, v, start, goal_row, orient, wr, wc, visited, queue, stamp):
    visited[start] = stamp
    queue[0] = start
    head = 0
    tail = 1

    while head < tail:
        cur = queue[head]
        head += 1
        r = cur // BOARD
        c = cur - r * BOARD
        if r == goal_row:
            return True

        if r > 0 and _edge_open_extra(h, v, r, c, r - 1, c, orient, wr, wc):
            nb = cur - BOARD
            if visited[nb] != stamp:
                visited[nb] = stamp
                queue[tail] = nb
                tail += 1
        if r < BOARD - 1 and _edge_open_extra(h, v, r, c, r + 1, c, orient, wr, wc):
            nb = cur + BOARD
            if visited[nb] != stamp:
                visited[nb] = stamp
                queue[tail] = nb
                tail += 1
        if c > 0 and _edge_open_extra(h, v, r, c, r, c - 1, orient, wr, wc):
            nb = cur - 1
            if visited[nb] != stamp:
                visited[nb] = stamp
                queue[tail] = nb
                tail += 1
        if c < BOARD - 1 and _edge_open_extra(h, v, r, c, r, c + 1, orient, wr, wc):
            nb = cur + 1
            if visited[nb] != stamp:
                visited[nb] = stamp
                queue[tail] = nb
                tail += 1
    return False


@njit(cache=True)
def distance_to_row_accel(h, v, goal_row, out):
    for i in range(81):
        out[i] = -1
    visited = np.zeros(81, np.int8)
    queue = np.empty(81, np.int16)
    base = goal_row * BOARD
    for c in range(BOARD):
        idx = base + c
        visited[idx] = 1
        out[idx] = 0
        queue[c] = idx
    head = 0
    tail = BOARD

    while head < tail:
        cur = queue[head]
        head += 1
        r = cur // BOARD
        c = cur - r * BOARD
        nd = out[cur] + 1

        if r > 0 and _edge_open(h, v, r, c, r - 1, c):
            nb = cur - BOARD
            if visited[nb] == 0:
                visited[nb] = 1
                out[nb] = nd
                queue[tail] = nb
                tail += 1
        if r < BOARD - 1 and _edge_open(h, v, r, c, r + 1, c):
            nb = cur + BOARD
            if visited[nb] == 0:
                visited[nb] = 1
                out[nb] = nd
                queue[tail] = nb
                tail += 1
        if c > 0 and _edge_open(h, v, r, c, r, c - 1):
            nb = cur - 1
            if visited[nb] == 0:
                visited[nb] = 1
                out[nb] = nd
                queue[tail] = nb
                tail += 1
        if c < BOARD - 1 and _edge_open(h, v, r, c, r, c + 1):
            nb = cur + 1
            if visited[nb] == 0:
                visited[nb] = 1
                out[nb] = nd
                queue[tail] = nb
                tail += 1


@njit(cache=True)
def _distance_plane(h, v, goal_row, plane):
    plane[:, :] = -1.0
    visited = np.zeros(81, np.int8)
    dist = np.zeros(81, np.int16)
    queue = np.empty(81, np.int16)
    base = goal_row * BOARD
    for c in range(BOARD):
        idx = base + c
        visited[idx] = 1
        dist[idx] = 0
        plane[goal_row, c] = 0.0
        queue[c] = idx
    head = 0
    tail = BOARD
    while head < tail:
        cur = queue[head]
        head += 1
        r = cur // BOARD
        c = cur - r * BOARD
        nd = dist[cur] + 1

        if r > 0 and _edge_open(h, v, r, c, r - 1, c):
            nb = cur - BOARD
            if visited[nb] == 0:
                visited[nb] = 1
                dist[nb] = nd
                plane[r - 1, c] = nd / 81.0
                queue[tail] = nb
                tail += 1
        if r < BOARD - 1 and _edge_open(h, v, r, c, r + 1, c):
            nb = cur + BOARD
            if visited[nb] == 0:
                visited[nb] = 1
                dist[nb] = nd
                plane[r + 1, c] = nd / 81.0
                queue[tail] = nb
                tail += 1
        if c > 0 and _edge_open(h, v, r, c, r, c - 1):
            nb = cur - 1
            if visited[nb] == 0:
                visited[nb] = 1
                dist[nb] = nd
                plane[r, c - 1] = nd / 81.0
                queue[tail] = nb
                tail += 1
        if c < BOARD - 1 and _edge_open(h, v, r, c, r, c + 1):
            nb = cur + 1
            if visited[nb] == 0:
                visited[nb] = 1
                dist[nb] = nd
                plane[r, c + 1] = nd / 81.0
                queue[tail] = nb
                tail += 1


@njit(cache=True)
def observation_accel(h, v, pos, walls_left, turn, ply, player, canonical_mask, out):
    h_c = np.zeros((WALLS, WALLS), np.uint8)
    v_c = np.zeros((WALLS, WALLS), np.uint8)
    if player == 0:
        my_r = int(pos[0, 0])
        my_c = int(pos[0, 1])
        op_r = int(pos[1, 0])
        op_c = int(pos[1, 1])
        my_walls = int(walls_left[0])
        op_walls = int(walls_left[1])
        for r in range(WALLS):
            for c in range(WALLS):
                h_c[r, c] = h[r, c]
                v_c[r, c] = v[r, c]
    else:
        my_r = 8 - int(pos[1, 0])
        my_c = 8 - int(pos[1, 1])
        op_r = 8 - int(pos[0, 0])
        op_c = 8 - int(pos[0, 1])
        my_walls = int(walls_left[1])
        op_walls = int(walls_left[0])
        for r in range(WALLS):
            for c in range(WALLS):
                h_c[r, c] = h[7 - r, 7 - c]
                v_c[r, c] = v[7 - r, 7 - c]

    for i in range(11):
        out[i, :, :] = 0.0

    out[0, my_r, my_c] = 1.0
    out[1, op_r, op_c] = 1.0
    out[2, :WALLS, :WALLS] = h_c
    out[3, :WALLS, :WALLS] = v_c
    out[4, :, :] = my_walls / 10.0
    out[5, :, :] = op_walls / 10.0

    _distance_plane(h_c, v_c, 0, out[6])
    _distance_plane(h_c, v_c, BOARD - 1, out[7])

    if player == turn:
        for r in range(WALLS):
            for c in range(WALLS):
                out[8, r, c] = canonical_mask[H_OFFSET + r * WALLS + c]
                out[9, r, c] = canonical_mask[V_OFFSET + r * WALLS + c]

    ply_norm = ply / 200.0
    if ply_norm > 1.0:
        ply_norm = 1.0
    out[10, :, :] = ply_norm


@njit(cache=True, inline="always")
def _cuts_all(pa, pb, pc, npaths, e0, e1):
    cut = pa[e0] or pa[e1]
    if npaths >= 2:
        cut = cut and (pb[e0] or pb[e1])
    if npaths >= 3:
        cut = cut and (pc[e0] or pc[e1])
    return cut


@njit(cache=True)
def legal_actions_accel(h, v, pos, walls_left, turn):
    out = np.zeros(NUM_ACTIONS, np.bool_)

    r = int(pos[turn, 0])
    c = int(pos[turn, 1])
    orow = int(pos[1 - turn, 0])
    ocol = int(pos[1 - turn, 1])

    # ------------------------------------------------------------------
    # Pawn movement and jumps
    # ------------------------------------------------------------------
    for d in range(4):
        tr = r + int(STEP_DR[d])
        tc = c + int(STEP_DC[d])
        if tr < 0 or tr >= BOARD or tc < 0 or tc >= BOARD:
            continue
        if not _edge_open(h, v, r, c, tr, tc):
            continue
        if tr != orow or tc != ocol:
            out[d] = True
            continue

        jr = tr + int(STEP_DR[d])
        jc = tc + int(STEP_DC[d])
        if (0 <= jr < BOARD and 0 <= jc < BOARD
                and _edge_open(h, v, tr, tc, jr, jc)):
            out[4 + d] = True
            continue

        for k in range(2):
            dr2 = orow + int(DIAG_DR[d, k])
            dc2 = ocol + int(DIAG_DC[d, k])
            if 0 <= dr2 < BOARD and 0 <= dc2 < BOARD:
                if _edge_open(h, v, orow, ocol, dr2, dc2):
                    out[int(DIAG_ACTION[d, k])] = True

    # ------------------------------------------------------------------
    # Walls
    # ------------------------------------------------------------------
    if walls_left[turn] <= 0:
        return out

    h_ok = np.zeros((WALLS, WALLS), np.bool_)
    v_ok = np.zeros((WALLS, WALLS), np.bool_)
    for wr in range(WALLS):
        for wc in range(WALLS):
            free = h[wr, wc] == 0 and v[wr, wc] == 0
            h_ok[wr, wc] = (
                free
                and (wc == 0 or h[wr, wc - 1] == 0)
                and (wc == WALLS - 1 or h[wr, wc + 1] == 0)
            )
            v_ok[wr, wc] = (
                free
                and (wr == 0 or v[wr - 1, wc] == 0)
                and (wr == WALLS - 1 or v[wr + 1, wc] == 0)
            )

    p0a = np.zeros(144, np.bool_)
    p0b = np.zeros(144, np.bool_)
    p0c = np.zeros(144, np.bool_)
    p1a = np.zeros(144, np.bool_)
    p1b = np.zeros(144, np.bool_)
    p1c = np.zeros(144, np.bool_)
    used0 = np.zeros(144, np.bool_)
    used1 = np.zeros(144, np.bool_)
    visited = np.zeros(81, np.int32)
    prev = np.empty(81, np.int16)
    queue = np.empty(81, np.int16)
    stamp = 1

    start0 = int(pos[0, 0]) * BOARD + int(pos[0, 1])
    start1 = int(pos[1, 0]) * BOARD + int(pos[1, 1])

    # Find up to three edge-disjoint routes for each player.  With three
    # routes a wall (two edges) can never disconnect that player.  With two
    # routes we only need an exact BFS when both routes are cut.
    paths0 = 0
    if _bfs_edges(h, v, start0, 0, used0, p0a, visited, prev, queue, stamp):
        paths0 = 1
        for i in range(144):
            used0[i] = used0[i] or p0a[i]
    # Always advance the epoch: a failed search leaves marks that must not be
    # reused by the next search (including the other player's search).
    stamp += 1
    if paths0 == 1:
        if _bfs_edges(h, v, start0, 0, used0, p0b, visited, prev, queue, stamp):
            paths0 = 2
            for i in range(144):
                used0[i] = used0[i] or p0b[i]
        stamp += 1
    if paths0 == 2:
        if _bfs_edges(h, v, start0, 0, used0, p0c, visited, prev, queue, stamp):
            paths0 = 3
        stamp += 1

    paths1 = 0
    if _bfs_edges(h, v, start1, BOARD - 1, used1, p1a, visited, prev, queue, stamp):
        paths1 = 1
        for i in range(144):
            used1[i] = used1[i] or p1a[i]
    stamp += 1
    if paths1 == 1:
        if _bfs_edges(h, v, start1, BOARD - 1, used1, p1b, visited, prev, queue, stamp):
            paths1 = 2
            for i in range(144):
                used1[i] = used1[i] or p1b[i]
        stamp += 1
    if paths1 == 2:
        if _bfs_edges(h, v, start1, BOARD - 1, used1, p1c, visited, prev, queue, stamp):
            paths1 = 3
        stamp += 1

    for wr in range(WALLS):
        for wc in range(WALLS):
            if not h_ok[wr, wc]:
                continue
            e0 = wr * BOARD + wc
            e1 = e0 + 1
            if paths0 >= 3 and paths1 >= 3:
                out[H_OFFSET + wr * WALLS + wc] = True
                continue
            if paths0 == 0 or paths1 == 0:
                continue
            aff0 = paths0 < 3 and _cuts_all(p0a, p0b, p0c, paths0, e0, e1)
            aff1 = paths1 < 3 and _cuts_all(p1a, p1b, p1c, paths1, e0, e1)
            legal = True
            if aff0:
                if not _reachable_extra(h, v, start0, 0, 0, wr, wc, visited, queue, stamp):
                    legal = False
                stamp += 1
            if legal and aff1:
                if not _reachable_extra(h, v, start1, BOARD - 1, 0, wr, wc, visited, queue, stamp):
                    legal = False
                stamp += 1
            if legal:
                out[H_OFFSET + wr * WALLS + wc] = True

    for wr in range(WALLS):
        for wc in range(WALLS):
            if not v_ok[wr, wc]:
                continue
            e0 = 72 + wr * WALLS + wc
            e1 = 72 + (wr + 1) * WALLS + wc
            if paths0 >= 3 and paths1 >= 3:
                out[V_OFFSET + wr * WALLS + wc] = True
                continue
            if paths0 == 0 or paths1 == 0:
                continue
            aff0 = paths0 < 3 and _cuts_all(p0a, p0b, p0c, paths0, e0, e1)
            aff1 = paths1 < 3 and _cuts_all(p1a, p1b, p1c, paths1, e0, e1)
            legal = True
            if aff0:
                if not _reachable_extra(h, v, start0, 0, 1, wr, wc, visited, queue, stamp):
                    legal = False
                stamp += 1
            if legal and aff1:
                if not _reachable_extra(h, v, start1, BOARD - 1, 1, wr, wc, visited, queue, stamp):
                    legal = False
                stamp += 1
            if legal:
                out[V_OFFSET + wr * WALLS + wc] = True

    return out


__all__ = [
    "NUMBA_AVAILABLE",
    "legal_actions_accel",
    "distance_to_row_accel",
    "observation_accel",
]
