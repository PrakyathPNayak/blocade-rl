"""Rules engine: movement, jumping, wall legality, rewards and canonical views."""

from __future__ import annotations

import numpy as np

from .constants import (
    ACTION_REMAP,
    BOARD_SIZE,
    DEFAULT_MAX_PLY,
    DIAGONAL_FOR_STEP,
    H_SEVERED_EDGES,
    H_WALL_OFFSET,
    MOVE_DELTAS,
    NUM_ACTIONS,
    NUM_MOVE_ACTIONS,
    PLAYER_GOAL_ROW,
    STEP_DIRECTIONS,
    V_SEVERED_EDGES,
    V_WALL_OFFSET,
    WALL_GRID_SIZE,
)
from .pathfinding import Pathfinder, path_edge_mask
from .state import State
from .accelerated import (
    NUMBA_AVAILABLE,
    distance_to_row_accel,
    legal_actions_accel,
    observation_accel,
)


class IllegalActionError(ValueError):
    """Raised when an action is not legal in the current position."""


class GameOverError(RuntimeError):
    """Raised when stepping a finished game."""


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


class BlocadeEngine:
    """Single-game Quoridor engine.

    Actions passed to :meth:`step` are *global* action ids.  Canonical
    (active-player-relative) actions are accepted by
    :meth:`step_canonical`; the mapping is an involution implemented by
    ``ACTION_REMAP``.
    """

    def __init__(
        self,
        state: State | None = None,
        max_ply: int = DEFAULT_MAX_PLY,
        use_numba: bool | None = None,
    ) -> None:
        self.max_ply = int(max_ply)
        self.state = State.initial() if state is None else state.clone()
        self.pf = Pathfinder()
        self._mask_cache = np.zeros(NUM_ACTIONS, dtype=bool)
        self._mask_valid = False
        self._canonical_cache = np.zeros(NUM_ACTIONS, dtype=bool)
        self._canonical_valid = False
        if use_numba is None:
            self.use_numba = NUMBA_AVAILABLE
        else:
            self.use_numba = bool(use_numba and NUMBA_AVAILABLE)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.state = State.initial()
        self._mask_valid = False
        self._canonical_valid = False

    def clone(self) -> "BlocadeEngine":
        return BlocadeEngine(
            state=self.state, max_ply=self.max_ply, use_numba=self.use_numba
        )

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def edge_open(h_walls: np.ndarray, v_walls: np.ndarray,
                  r1: int, c1: int, r2: int, c2: int) -> bool:
        """True if two orthogonally adjacent tiles are connected."""
        if r1 == r2:
            c = c1 if c1 < c2 else c2
            if c < 0 or c >= WALL_GRID_SIZE:
                return False
            if r1 < WALL_GRID_SIZE and v_walls[r1, c]:
                return False
            if r1 > 0 and v_walls[r1 - 1, c]:
                return False
            return True
        if c1 == c2:
            r = r1 if r1 < r2 else r2
            if r < 0 or r >= WALL_GRID_SIZE:
                return False
            if c1 < WALL_GRID_SIZE and h_walls[r, c1]:
                return False
            if c1 > 0 and h_walls[r, c1 - 1]:
                return False
            return True
        return False

    def _wall_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised overlap/crossing check for every wall anchor."""
        h = self.state.h_walls
        v = self.state.v_walls
        # A wall may not share an anchor with a wall of either orientation
        # (duplicates and '+' crossings are both rejected).
        h_ok = (h == 0) & (v == 0)
        h_ok[:, 1:] &= h[:, :-1] == 0
        h_ok[:, :-1] &= h[:, 1:] == 0

        v_ok = (h == 0) & (v == 0)
        v_ok[1:, :] &= v[:-1, :] == 0
        v_ok[:-1, :] &= v[1:, :] == 0
        return h_ok, v_ok

    # ------------------------------------------------------------------
    # Pawn movement
    # ------------------------------------------------------------------
    def _legal_move_actions(self) -> list[int]:
        st = self.state
        turn = st.current_player
        r, c = int(st.pos[turn, 0]), int(st.pos[turn, 1])
        orow, ocol = int(st.pos[1 - turn, 0]), int(st.pos[1 - turn, 1])
        h, v = st.h_walls, st.v_walls
        actions: list[int] = []

        for d, (dr, dc) in enumerate(STEP_DIRECTIONS):
            tr, tc = r + dr, c + dc
            if not _in_bounds(tr, tc):
                continue
            if not self.edge_open(h, v, r, c, tr, tc):
                continue
            if (tr, tc) != (orow, ocol):
                actions.append(d)
                continue

            # Opponent directly adjacent: straight jump or diagonal jumps.
            jr, jc = tr + dr, tc + dc
            if _in_bounds(jr, jc) and self.edge_open(h, v, tr, tc, jr, jc):
                actions.append(4 + d)
            else:
                for pdr, pdc, diag_action in DIAGONAL_FOR_STEP[d]:
                    dr2, dc2 = orow + pdr, ocol + pdc
                    if not _in_bounds(dr2, dc2):
                        continue
                    if self.edge_open(h, v, orow, ocol, dr2, dc2):
                        actions.append(diag_action)
        return actions

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def legal_actions(self) -> np.ndarray:
        """Boolean mask of global legal actions (shape ``(140,)``).

        The returned array is engine-owned and must be treated as read-only.
        """
        if self._mask_valid:
            return self._mask_cache

        mask = self._mask_cache
        mask.fill(False)
        self._mask_valid = True

        if self.state.done:
            return mask

        if self.use_numba:
            st = self.state
            mask[:] = legal_actions_accel(
                st.h_walls,
                st.v_walls,
                st.pos,
                st.walls_left,
                int(st.current_player),
            )
            return mask

        for action in self._legal_move_actions():
            mask[action] = True

        self._fill_legal_wall_actions(mask)
        return mask

    def _fill_legal_wall_actions(self, mask: np.ndarray) -> None:
        st = self.state
        turn = st.current_player
        if st.walls_left[turn] <= 0:
            return

        h, v = st.h_walls, st.v_walls
        h_ok, v_ok = self._wall_geometry()
        if not (h_ok.any() or v_ok.any()):
            return

        pf = self.pf
        p0 = pf.shortest_path(h, v, int(st.pos[0, 0]) * BOARD_SIZE + int(st.pos[0, 1]),
                              PLAYER_GOAL_ROW[0])
        p1 = pf.shortest_path(h, v, int(st.pos[1, 0]) * BOARD_SIZE + int(st.pos[1, 1]),
                              PLAYER_GOAL_ROW[1])
        e0 = path_edge_mask(p0)
        e1 = path_edge_mask(p1)
        no_path0 = p0 is None
        no_path1 = p1 is None

        # Every candidate that does not cut an edge of either player's current
        # shortest path is immediately legal: that path is still available.
        union = e0 | e1
        conflict_h = union[H_SEVERED_EDGES].any(axis=1).reshape(WALL_GRID_SIZE, WALL_GRID_SIZE)
        conflict_v = union[V_SEVERED_EDGES].any(axis=1).reshape(WALL_GRID_SIZE, WALL_GRID_SIZE)

        pass_h = h_ok & ~conflict_h
        pass_v = v_ok & ~conflict_v
        mask[H_WALL_OFFSET:H_WALL_OFFSET + 64] = pass_h.reshape(-1)
        mask[V_WALL_OFFSET:V_WALL_OFFSET + 64] = pass_v.reshape(-1)

        # Only walls that cut a known shortest path (plus the pathological
        # no-path case) need a connectivity check.
        uncertain_h = h_ok & (conflict_h | no_path0 | no_path1)
        uncertain_v = v_ok & (conflict_v | no_path0 | no_path1)
        if not (uncertain_h.any() or uncertain_v.any()):
            return

        base_masks = pf.wall_masks(h, v)
        start0 = int(st.pos[0, 0]) * BOARD_SIZE + int(st.pos[0, 1])
        start1 = int(st.pos[1, 0]) * BOARD_SIZE + int(st.pos[1, 1])

        for wr, wc in np.argwhere(uncertain_h):
            wr = int(wr)
            wc = int(wc)
            sev = H_SEVERED_EDGES[wr * WALL_GRID_SIZE + wc]
            affected0 = no_path0 or e0[sev[0]] or e0[sev[1]]
            affected1 = no_path1 or e1[sev[0]] or e1[sev[1]]
            legal = True
            if affected0 and not pf.reachable_masks(base_masks, start0, 0, (0, wr, wc)):
                legal = False
            elif affected1 and not pf.reachable_masks(base_masks, start1, BOARD_SIZE - 1, (0, wr, wc)):
                legal = False
            if legal:
                mask[H_WALL_OFFSET + wr * WALL_GRID_SIZE + wc] = True

        for wr, wc in np.argwhere(uncertain_v):
            wr = int(wr)
            wc = int(wc)
            sev = V_SEVERED_EDGES[wr * WALL_GRID_SIZE + wc]
            affected0 = no_path0 or e0[sev[0]] or e0[sev[1]]
            affected1 = no_path1 or e1[sev[0]] or e1[sev[1]]
            legal = True
            if affected0 and not pf.reachable_masks(base_masks, start0, 0, (1, wr, wc)):
                legal = False
            elif affected1 and not pf.reachable_masks(base_masks, start1, BOARD_SIZE - 1, (1, wr, wc)):
                legal = False
            if legal:
                mask[V_WALL_OFFSET + wr * WALL_GRID_SIZE + wc] = True

    def _canonical_mask_internal(self) -> np.ndarray:
        if not self._canonical_valid:
            mask = self.legal_actions()
            if self.state.current_player == 1:
                self._canonical_cache[:] = mask[ACTION_REMAP]
            else:
                self._canonical_cache[:] = mask
            self._canonical_valid = True
        return self._canonical_cache

    def canonical_action_mask(self) -> np.ndarray:
        """Legal actions in the active player's canonical frame."""
        return self._canonical_mask_internal().copy()

    def is_legal(self, action: int) -> bool:
        return bool(self.legal_actions()[action])

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def apply(self, action: int) -> tuple[float, bool]:
        """Apply a global action, returning ``(reward_for_actor, done)``."""
        if self.state.done:
            raise GameOverError("cannot step a finished game")
        if not self.legal_actions()[action]:
            raise IllegalActionError(f"illegal action {action}")
        return self._apply_unchecked(int(action))

    def _apply_unchecked(self, action: int) -> tuple[float, bool]:
        st = self.state
        turn = st.current_player
        reward = 0.0

        if action < NUM_MOVE_ACTIONS:
            dr, dc = MOVE_DELTAS[action]
            st.pos[turn, 0] += dr
            st.pos[turn, 1] += dc
            if int(st.pos[turn, 0]) == PLAYER_GOAL_ROW[turn]:
                st.done = True
                st.winner = turn
                reward = 1.0
        elif action < V_WALL_OFFSET:
            idx = action - H_WALL_OFFSET
            wr, wc = divmod(idx, WALL_GRID_SIZE)
            st.h_walls[wr, wc] = 1
            st.walls_left[turn] -= 1
        else:
            idx = action - V_WALL_OFFSET
            wr, wc = divmod(idx, WALL_GRID_SIZE)
            st.v_walls[wr, wc] = 1
            st.walls_left[turn] -= 1

        st.ply += 1
        if not st.done and st.ply >= self.max_ply:
            st.done = True
            st.winner = -1
            reward = 0.0

        if not st.done:
            st.current_player = 1 - turn

        self._mask_valid = False
        self._canonical_valid = False
        return reward, st.done

    def step(self, action: int):
        """Apply a global action and return ``(obs, reward, done, info)``."""
        actor = self.state.current_player
        reward, done = self.apply(action)
        info = {
            "player": actor,
            "action": int(action),
            "ply": self.state.ply,
            "winner": self.state.winner,
            "done": done,
            "action_mask": self.canonical_action_mask(),
        }
        return self.observation(), reward, done, info

    def apply_canonical(self, action: int) -> tuple[float, bool]:
        """State-only update with an action in the active player's frame."""
        if self.state.current_player == 1:
            action = int(ACTION_REMAP[action])
        return self.apply(int(action))

    def step_canonical(self, action: int):
        """Apply an action expressed in the active player's canonical frame."""
        if self.state.current_player == 1:
            action = int(ACTION_REMAP[action])
        return self.step(action)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def observation(self, player: int | None = None) -> np.ndarray:
        """``(11, 9, 9) float32`` canonical observation.

        With ``player=None`` the view is that of the player to move.  Passing
        ``player`` explicitly gives that player's canonical view; legal-wall
        planes are only populated when that player is the one to move.
        """
        st = self.state
        if player is None:
            player = st.current_player
        player = int(player)

        if self.use_numba:
            if player == st.current_player:
                cm = self._canonical_mask_internal()
            else:
                cm = np.zeros(NUM_ACTIONS, dtype=bool)
            obs = np.empty((11, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
            observation_accel(
                st.h_walls,
                st.v_walls,
                st.pos,
                st.walls_left,
                int(st.current_player),
                int(st.ply),
                player,
                cm,
                obs,
            )
            return obs

        if player == 0:
            h_c = st.h_walls
            v_c = st.v_walls
            my_r, my_c = int(st.pos[0, 0]), int(st.pos[0, 1])
            op_r, op_c = int(st.pos[1, 0]), int(st.pos[1, 1])
            my_walls = int(st.walls_left[0])
            op_walls = int(st.walls_left[1])
        else:
            h_c = st.h_walls[::-1, ::-1]
            v_c = st.v_walls[::-1, ::-1]
            my_r, my_c = BOARD_SIZE - 1 - int(st.pos[1, 0]), BOARD_SIZE - 1 - int(st.pos[1, 1])
            op_r, op_c = BOARD_SIZE - 1 - int(st.pos[0, 0]), BOARD_SIZE - 1 - int(st.pos[0, 1])
            my_walls = int(st.walls_left[1])
            op_walls = int(st.walls_left[0])

        obs = np.zeros((11, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        obs[0, my_r, my_c] = 1.0
        obs[1, op_r, op_c] = 1.0
        obs[2, :WALL_GRID_SIZE, :WALL_GRID_SIZE] = h_c
        obs[3, :WALL_GRID_SIZE, :WALL_GRID_SIZE] = v_c
        obs[4].fill(my_walls / 10.0)
        obs[5].fill(op_walls / 10.0)

        dist_my = self._distance_to_row(h_c, v_c, 0)
        dist_op = self._distance_to_row(h_c, v_c, BOARD_SIZE - 1)
        obs[6] = np.where(dist_my >= 0, dist_my / 81.0, -1.0).reshape(BOARD_SIZE, BOARD_SIZE)
        obs[7] = np.where(dist_op >= 0, dist_op / 81.0, -1.0).reshape(BOARD_SIZE, BOARD_SIZE)

        if player == st.current_player:
            cm = self.canonical_action_mask()
            obs[8, :WALL_GRID_SIZE, :WALL_GRID_SIZE] = cm[H_WALL_OFFSET:V_WALL_OFFSET].reshape(
                WALL_GRID_SIZE, WALL_GRID_SIZE)
            obs[9, :WALL_GRID_SIZE, :WALL_GRID_SIZE] = cm[V_WALL_OFFSET:].reshape(
                WALL_GRID_SIZE, WALL_GRID_SIZE)

        obs[10].fill(min(st.ply / 200.0, 1.0))
        return obs

    def _distance_to_row(self, h_c: np.ndarray, v_c: np.ndarray, goal_row: int) -> np.ndarray:
        if self.use_numba:
            out = np.empty(81, dtype=np.int16)
            distance_to_row_accel(
                np.ascontiguousarray(h_c), np.ascontiguousarray(v_c), goal_row, out
            )
            return out
        return self.pf.distance_to_row(h_c, v_c, goal_row)

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover
        return f"BlocadeEngine({self.state!r})"


__all__ = ["BlocadeEngine", "IllegalActionError", "GameOverError"]
