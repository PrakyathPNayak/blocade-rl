"""Heuristic baseline: shortest-path movement plus greedy wall blocking."""

from __future__ import annotations

import numpy as np

from ..core.constants import (
    BOARD_SIZE,
    H_WALL_OFFSET,
    MOVE_DELTAS,
    V_WALL_OFFSET,
    WALL_GRID_SIZE,
)
from ..core.pathfinding import Pathfinder


class ShortestPathBot:
    """Moves along a BFS shortest path and greedily blocks the opponent.

    With probability ``wall_prob`` the bot tries a wall that maximises
    ``dist_opp - dist_self`` (if at least one wall improves that quantity).
    Otherwise it takes a pawn action that minimises its own distance to the
    goal row.  All decisions are made in the active player's canonical frame
    and returned as canonical action ids.
    """

    def __init__(self, seed: int | None = None, wall_prob: float = 0.30):
        self.rng = np.random.default_rng(seed)
        self.wall_prob = float(wall_prob)
        self.pf = Pathfinder()

    # ------------------------------------------------------------------
    def select_action(self, engine) -> int:
        mask = engine.canonical_action_mask()
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            return 0

        wall_actions = legal[legal >= 12]
        move_actions = legal[legal < 12]
        if wall_actions.size and self.rng.random() < self.wall_prob:
            wall = self._best_wall(engine, wall_actions)
            if wall is not None:
                return wall
        if move_actions.size:
            return self._best_move(engine, move_actions)
        return int(self.rng.choice(legal))

    __call__ = select_action

    # ------------------------------------------------------------------
    def _canonical_view(self, state):
        if state.current_player == 0:
            return (
                state.h_walls,
                state.v_walls,
                int(state.pos[0, 0]), int(state.pos[0, 1]),
                int(state.pos[1, 0]), int(state.pos[1, 1]),
            )
        return (
            state.h_walls[::-1, ::-1],
            state.v_walls[::-1, ::-1],
            BOARD_SIZE - 1 - int(state.pos[1, 0]), BOARD_SIZE - 1 - int(state.pos[1, 1]),
            BOARD_SIZE - 1 - int(state.pos[0, 0]), BOARD_SIZE - 1 - int(state.pos[0, 1]),
        )

    def _best_move(self, engine, move_actions: np.ndarray) -> int:
        h, v, my_r, my_c, _, _ = self._canonical_view(engine.state)
        dist = self.pf.distance_to_row(h, v, 0)
        best_value = 10_000
        best: list[int] = []
        for action in move_actions:
            dr, dc = MOVE_DELTAS[int(action)]
            r, c = my_r + dr, my_c + dc
            value = int(dist[r * BOARD_SIZE + c])
            if value < 0:
                continue
            if value < best_value:
                best_value = value
                best = [int(action)]
            elif value == best_value:
                best.append(int(action))
        if not best:
            return int(self.rng.choice(move_actions))
        return int(self.rng.choice(best))

    def _best_wall(self, engine, wall_actions: np.ndarray) -> int | None:
        h, v, my_r, my_c, op_r, op_c = self._canonical_view(engine.state)
        h = h.copy()
        v = v.copy()
        my_idx = my_r * BOARD_SIZE + my_c
        op_idx = op_r * BOARD_SIZE + op_c

        base_my = self.pf.shortest_distance(h, v, my_idx, 0)
        base_op = self.pf.shortest_distance(h, v, op_idx, BOARD_SIZE - 1)
        if base_my < 0 or base_op < 0:
            return None
        base_score = base_op - base_my

        best_score = base_score
        best: list[int] = []
        for action in wall_actions:
            action = int(action)
            if action < V_WALL_OFFSET:
                wr, wc = divmod(action - H_WALL_OFFSET, WALL_GRID_SIZE)
                h[wr, wc] = 1
                my_len = self.pf.shortest_distance(h, v, my_idx, 0)
                op_len = self.pf.shortest_distance(h, v, op_idx, BOARD_SIZE - 1)
                h[wr, wc] = 0
            else:
                wr, wc = divmod(action - V_WALL_OFFSET, WALL_GRID_SIZE)
                v[wr, wc] = 1
                my_len = self.pf.shortest_distance(h, v, my_idx, 0)
                op_len = self.pf.shortest_distance(h, v, op_idx, BOARD_SIZE - 1)
                v[wr, wc] = 0
            if my_len < 0 or op_len < 0:
                continue
            score = op_len - my_len
            if score > best_score:
                best_score = score
                best = [action]
            elif score == best_score and score > base_score:
                best.append(action)

        if not best:
            return None
        return int(self.rng.choice(best))
