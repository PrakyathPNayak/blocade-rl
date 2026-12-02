"""Compact mutable game state.

The state owns four small NumPy arrays.  A fresh array set is ~210 bytes, so
cloning is cheap enough for MCTS while still keeping the hot path allocation
free after reset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (
    BOARD_SIZE,
    DEFAULT_MAX_PLY,
    INITIAL_WALLS,
    PLAYER_START,
    WALL_GRID_SIZE,
)


@dataclass(slots=True)
class State:
    """Mutable Quoridor/Blocade position.

    ``winner`` is ``-1`` while the game is unfinished or drawn, otherwise the
    winning player index.  ``done`` distinguishes an actual terminal state from
    a live one.
    """

    pos: np.ndarray          # (2, 2) int8   [player, (row, col)]
    walls_left: np.ndarray   # (2,)   int8
    h_walls: np.ndarray      # (8, 8) uint8
    v_walls: np.ndarray      # (8, 8) uint8
    current_player: int = 0
    ply: int = 0
    done: bool = False
    winner: int = -1

    @classmethod
    def initial(cls) -> "State":
        pos = np.asarray(PLAYER_START, dtype=np.int8).copy()
        walls = np.full(2, INITIAL_WALLS, dtype=np.int8)
        return cls(
            pos=pos,
            walls_left=walls,
            h_walls=np.zeros((WALL_GRID_SIZE, WALL_GRID_SIZE), dtype=np.uint8),
            v_walls=np.zeros((WALL_GRID_SIZE, WALL_GRID_SIZE), dtype=np.uint8),
        )

    def clone(self) -> "State":
        return State(
            pos=self.pos.copy(),
            walls_left=self.walls_left.copy(),
            h_walls=self.h_walls.copy(),
            v_walls=self.v_walls.copy(),
            current_player=self.current_player,
            ply=self.ply,
            done=self.done,
            winner=self.winner,
        )

    def mirrored(self) -> "State":
        """Return the state rotated 180 degrees with the players swapped.

        This is the canonical self-play transform: the mirrored state's active
        player sees exactly the same canonical board as the original's active
        player.
        """
        pos = np.empty_like(self.pos)
        pos[0] = (BOARD_SIZE - 1) - self.pos[1]
        pos[1] = (BOARD_SIZE - 1) - self.pos[0]
        winner = self.winner
        if self.done and winner >= 0:
            winner = 1 - winner
        return State(
            pos=pos,
            walls_left=self.walls_left[::-1].copy(),
            h_walls=self.h_walls[::-1, ::-1].copy(),
            v_walls=self.v_walls[::-1, ::-1].copy(),
            current_player=1 - self.current_player,
            ply=self.ply,
            done=self.done,
            winner=winner,
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    @property
    def active_pos(self) -> tuple[int, int]:
        r, c = self.pos[self.current_player]
        return int(r), int(c)

    @property
    def opponent(self) -> int:
        return 1 - self.current_player

    def copy_from(self, other: "State") -> None:
        """In-place copy used by environments that reuse a state object."""
        self.pos[...] = other.pos
        self.walls_left[...] = other.walls_left
        self.h_walls[...] = other.h_walls
        self.v_walls[...] = other.v_walls
        self.current_player = other.current_player
        self.ply = other.ply
        self.done = other.done
        self.winner = other.winner

    def validate(self, max_ply: int = DEFAULT_MAX_PLY) -> None:
        """Raise ``ValueError`` if the state violates basic invariants."""
        if self.pos.shape != (2, 2):
            raise ValueError("pos must have shape (2, 2)")
        if self.h_walls.shape != (WALL_GRID_SIZE, WALL_GRID_SIZE):
            raise ValueError("h_walls must have shape (8, 8)")
        if self.v_walls.shape != (WALL_GRID_SIZE, WALL_GRID_SIZE):
            raise ValueError("v_walls must have shape (8, 8)")
        if not (0 <= self.current_player <= 1):
            raise ValueError("current_player must be 0 or 1")
        if np.any(self.pos < 0) or np.any(self.pos >= BOARD_SIZE):
            raise ValueError("pawn outside board")
        if np.any(self.walls_left < 0) or np.any(self.walls_left > INITIAL_WALLS):
            raise ValueError("walls_left out of range")
        if self.ply < 0 or self.ply > max_ply:
            raise ValueError("ply out of range")
        if self.done and not (-1 <= self.winner <= 1):
            raise ValueError("invalid winner")
        if not self.done and self.winner != -1:
            raise ValueError("live state must have winner = -1")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"State(pos={self.pos.tolist()}, walls_left={self.walls_left.tolist()}, "
            f"player={self.current_player}, ply={self.ply}, done={self.done}, "
            f"winner={self.winner})"
        )
