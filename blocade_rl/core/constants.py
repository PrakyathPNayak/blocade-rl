"""Board geometry, action encoding and static lookup tables.

Coordinate conventions
----------------------
Tiles are ``(r, c)`` with ``r, c in [0, 8]``.  Row 0 is the top edge (Player 1's
goal) and row 8 the bottom edge (Player 0's goal).

Wall anchors are ``(wr, wc)`` with ``wr, wc in [0, 7]``.  An anchor is the
top-left cell of the wall's 2-cell footprint:

* ``H`` at ``(wr, wc)`` blocks the vertical edges below cells
  ``(wr, wc)`` and ``(wr, wc + 1)``.
* ``V`` at ``(wr, wc)`` blocks the horizontal edges right of cells
  ``(wr, wc)`` and ``(wr + 1, wc)``.

This makes each wall exactly two tile-edges long and keeps the anchor set at
``8 x 8``.
"""

from __future__ import annotations

import numpy as np

BOARD_SIZE = 9
WALL_GRID_SIZE = 8
NUM_TILES = BOARD_SIZE * BOARD_SIZE
NUM_WALL_ANCHORS = WALL_GRID_SIZE * WALL_GRID_SIZE
NUM_ACTIONS = 140
NUM_MOVE_ACTIONS = 12
H_WALL_OFFSET = 12
V_WALL_OFFSET = 76
NUM_WALL_ACTIONS = 64
INITIAL_WALLS = 10
DEFAULT_MAX_PLY = 200

# Action ids 0..3 are single steps, 4..7 straight jumps, 8..11 diagonal jumps.
NORTH, SOUTH, WEST, EAST = 0, 1, 2, 3
STEP_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
JUMP_DIRECTIONS = ((-2, 0), (2, 0), (0, -2), (0, 2))
DIAGONAL_DIRECTIONS = ((-1, -1), (-1, 1), (1, -1), (1, 1))

#: Destination delta for every one of the 12 pawn actions.  The mapping is
#: context-free, which is what makes the discrete action space bijective.
MOVE_DELTAS = STEP_DIRECTIONS + JUMP_DIRECTIONS + DIAGONAL_DIRECTIONS

#: For a blocked step direction ``d`` the two diagonal destinations are
#: ``O + perp`` where ``O`` is the opponent's tile.  Entries are
#: ``(dr, dc, action_id)`` expressed relative to ``O``.
DIAGONAL_FOR_STEP = {
    NORTH: ((0, -1, 8), (0, 1, 9)),     # NW, NE
    SOUTH: ((0, -1, 10), (0, 1, 11)),   # SW, SE
    WEST: ((-1, 0, 8), (1, 0, 10)),     # NW, SW
    EAST: ((-1, 0, 9), (1, 0, 11)),     # NE, SE
}

H_WALL_ACTION = H_WALL_OFFSET
V_WALL_ACTION = V_WALL_OFFSET


def h_wall_index(wr: int, wc: int) -> int:
    """Flat anchor index in ``[0, 64)`` for a horizontal wall."""
    return wr * WALL_GRID_SIZE + wc


def v_wall_index(wr: int, wc: int) -> int:
    """Flat anchor index in ``[0, 64)`` for a vertical wall."""
    return wr * WALL_GRID_SIZE + wc


def h_wall_action(wr: int, wc: int) -> int:
    return H_WALL_OFFSET + h_wall_index(wr, wc)


def v_wall_action(wr: int, wc: int) -> int:
    return V_WALL_OFFSET + v_wall_index(wr, wc)


def decode_wall_action(action: int) -> tuple[int, int, int]:
    """Return ``(orientation, wr, wc)`` where orientation is 0 for H, 1 for V."""
    if H_WALL_OFFSET <= action < V_WALL_OFFSET:
        idx = action - H_WALL_OFFSET
        return 0, idx // WALL_GRID_SIZE, idx % WALL_GRID_SIZE
    if V_WALL_OFFSET <= action < NUM_ACTIONS:
        idx = action - V_WALL_OFFSET
        return 1, idx // WALL_GRID_SIZE, idx % WALL_GRID_SIZE
    raise ValueError(f"action {action} is not a wall action")


def _build_action_remap() -> np.ndarray:
    """Involution mapping canonical actions to global actions (180 deg rotation).

    The board is rotated by 180 degrees: tile ``(r, c) -> (8-r, 8-c)`` and wall
    anchor ``(wr, wc) -> (7-wr, 7-wc)``.  H/V orientation is preserved.
    """
    remap = [1, 0, 3, 2, 5, 4, 7, 6, 11, 10, 9, 8]
    for wr in range(WALL_GRID_SIZE):
        for wc in range(WALL_GRID_SIZE):
            remap.append(H_WALL_OFFSET + (WALL_GRID_SIZE - 1 - wr) * WALL_GRID_SIZE
                         + (WALL_GRID_SIZE - 1 - wc))
    for wr in range(WALL_GRID_SIZE):
        for wc in range(WALL_GRID_SIZE):
            remap.append(V_WALL_OFFSET + (WALL_GRID_SIZE - 1 - wr) * WALL_GRID_SIZE
                         + (WALL_GRID_SIZE - 1 - wc))
    return np.asarray(remap, dtype=np.int16)


#: ``ACTION_REMAP[a]`` is the global action corresponding to canonical action
#: ``a``.  It is its own inverse.
ACTION_REMAP = _build_action_remap()

# ---------------------------------------------------------------------------
# Edge coding used by the shortest-path fast path.
#
# Vertical edge between (r, c) and (r+1, c):  code = r * 9 + c            [0, 72)
# Horizontal edge between (r, c) and (r, c+1): code = 72 + r * 8 + c       [72, 144)
# ---------------------------------------------------------------------------
NUM_EDGE_CODES = 144
EDGE_CODE_OFFSET_H = 72

#: ``H_SEVERED_EDGES[i]`` contains the two vertical edge codes cut by the
#: horizontal wall at flat anchor index ``i``.
H_SEVERED_EDGES = np.empty((NUM_WALL_ANCHORS, 2), dtype=np.int16)
V_SEVERED_EDGES = np.empty((NUM_WALL_ANCHORS, 2), dtype=np.int16)
for _wr in range(WALL_GRID_SIZE):
    for _wc in range(WALL_GRID_SIZE):
        _i = _wr * WALL_GRID_SIZE + _wc
        H_SEVERED_EDGES[_i, 0] = _wr * BOARD_SIZE + _wc
        H_SEVERED_EDGES[_i, 1] = _wr * BOARD_SIZE + _wc + 1
        V_SEVERED_EDGES[_i, 0] = EDGE_CODE_OFFSET_H + _wr * WALL_GRID_SIZE + _wc
        V_SEVERED_EDGES[_i, 1] = EDGE_CODE_OFFSET_H + (_wr + 1) * WALL_GRID_SIZE + _wc

# ---------------------------------------------------------------------------
# Bitboard masks for the 81-tile flood fill.
# ---------------------------------------------------------------------------
ALL_TILES_MASK = (1 << NUM_TILES) - 1
ROW_MASKS = tuple(
    sum(1 << (r * BOARD_SIZE + c) for c in range(BOARD_SIZE))
    for r in range(BOARD_SIZE)
)
COL_MASKS = tuple(
    sum(1 << (r * BOARD_SIZE + c) for r in range(BOARD_SIZE))
    for c in range(BOARD_SIZE)
)
NOT_ROW0 = ALL_TILES_MASK & ~ROW_MASKS[0]
NOT_ROW8 = ALL_TILES_MASK & ~ROW_MASKS[BOARD_SIZE - 1]
NOT_COL0 = ALL_TILES_MASK & ~COL_MASKS[0]
NOT_COL8 = ALL_TILES_MASK & ~COL_MASKS[BOARD_SIZE - 1]

#: Bit for each cell's wall footprint, used when deriving flood-fill masks.
H_CELL_BITS = tuple(
    tuple((1 << (wr * BOARD_SIZE + wc)) | (1 << (wr * BOARD_SIZE + wc + 1))
          for wc in range(WALL_GRID_SIZE))
    for wr in range(WALL_GRID_SIZE)
)
H_BELOW_BITS = tuple(
    tuple((1 << ((wr + 1) * BOARD_SIZE + wc)) | (1 << ((wr + 1) * BOARD_SIZE + wc + 1))
          for wc in range(WALL_GRID_SIZE))
    for wr in range(WALL_GRID_SIZE)
)
V_RIGHT_BITS = tuple(
    tuple((1 << (wr * BOARD_SIZE + wc + 1)) | (1 << ((wr + 1) * BOARD_SIZE + wc + 1))
          for wc in range(WALL_GRID_SIZE))
    for wr in range(WALL_GRID_SIZE)
)
V_LEFT_BITS = tuple(
    tuple((1 << (wr * BOARD_SIZE + wc)) | (1 << ((wr + 1) * BOARD_SIZE + wc))
          for wc in range(WALL_GRID_SIZE))
    for wr in range(WALL_GRID_SIZE)
)

PLAYER_GOAL_ROW = (0, BOARD_SIZE - 1)
PLAYER_START = ((BOARD_SIZE - 1, 4), (0, 4))

__all__ = [
    "BOARD_SIZE",
    "WALL_GRID_SIZE",
    "NUM_TILES",
    "NUM_WALL_ANCHORS",
    "NUM_ACTIONS",
    "NUM_MOVE_ACTIONS",
    "H_WALL_OFFSET",
    "V_WALL_OFFSET",
    "NUM_WALL_ACTIONS",
    "INITIAL_WALLS",
    "DEFAULT_MAX_PLY",
    "NORTH",
    "SOUTH",
    "WEST",
    "EAST",
    "STEP_DIRECTIONS",
    "JUMP_DIRECTIONS",
    "DIAGONAL_DIRECTIONS",
    "MOVE_DELTAS",
    "DIAGONAL_FOR_STEP",
    "ACTION_REMAP",
    "H_SEVERED_EDGES",
    "V_SEVERED_EDGES",
    "PLAYER_GOAL_ROW",
    "PLAYER_START",
    "h_wall_index",
    "v_wall_index",
    "h_wall_action",
    "v_wall_action",
    "decode_wall_action",
]
