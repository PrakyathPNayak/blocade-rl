"""Wall overlap, crossing, inventory and path-preservation rules."""

from __future__ import annotations

import numpy as np

from blocade_rl import BlocadeEngine
from blocade_rl.core import Pathfinder, State
from blocade_rl.core.constants import (
    BOARD_SIZE,
    H_WALL_OFFSET,
    V_WALL_OFFSET,
    h_wall_action,
    v_wall_action,
)


def make_engine(p0=(8, 4), p1=(0, 4), h=(), v=(), current_player=0, walls=(10, 10)):
    st = State.initial()
    st.pos[0] = p0
    st.pos[1] = p1
    st.current_player = current_player
    st.walls_left[:] = walls
    for wr, wc in h:
        st.h_walls[wr, wc] = 1
    for wr, wc in v:
        st.v_walls[wr, wc] = 1
    return BlocadeEngine(st)


def test_fresh_board_allows_every_wall():
    engine = BlocadeEngine()
    mask = engine.legal_actions()
    assert mask[H_WALL_OFFSET:H_WALL_OFFSET + 64].all()
    assert mask[V_WALL_OFFSET:].all()


def test_horizontal_overlap_rejected():
    engine = make_engine(h=[(4, 4)])
    mask = engine.legal_actions()
    assert not mask[h_wall_action(4, 4)]
    assert not mask[h_wall_action(4, 3)]
    assert not mask[h_wall_action(4, 5)]
    # Distance-2 anchors on the same line do not overlap.
    assert mask[h_wall_action(4, 2)]
    assert mask[h_wall_action(4, 6)]
    # Different row is independent.
    assert mask[h_wall_action(3, 4)]
    assert mask[h_wall_action(5, 4)]


def test_vertical_overlap_rejected():
    engine = make_engine(v=[(4, 4)])
    mask = engine.legal_actions()
    assert not mask[v_wall_action(3, 4)]
    assert not mask[v_wall_action(5, 4)]
    assert mask[v_wall_action(2, 4)]
    assert mask[v_wall_action(6, 4)]
    assert mask[v_wall_action(4, 3)]
    assert mask[v_wall_action(4, 5)]


def test_crossing_walls_rejected():
    engine = make_engine(h=[(4, 4)])
    mask = engine.legal_actions()
    assert not mask[v_wall_action(4, 4)]
    assert not mask[h_wall_action(4, 4)]

    engine = make_engine(v=[(4, 4)])
    mask = engine.legal_actions()
    assert not mask[h_wall_action(4, 4)]


def test_zero_inventory_rejects_walls():
    engine = make_engine(walls=(0, 10))
    mask = engine.legal_actions()
    assert not mask[12:].any()
    # Movement is still available.
    assert mask[:12].any()


def test_wall_increments_ply_and_decrements_inventory():
    engine = make_engine()
    engine.apply(h_wall_action(2, 2))
    assert engine.state.h_walls[2, 2] == 1
    assert engine.state.walls_left[0] == 9
    assert engine.state.ply == 1
    assert engine.state.current_player == 1


def test_spiral_trap_build_is_legal_final_seal_rejected():
    """Winding one-tile corridor around Player 1.

    The corridor is built one legal wall at a time.  Once complete, the single
    wall that would seal its only exit must be rejected by the path check even
    though its geometry is valid.
    """
    st = State.initial()
    st.pos[1] = (4, 4)
    st.current_player = 1
    engine = BlocadeEngine(st)
    pf = Pathfinder()

    walls = [
        ("H", 0, 0), ("H", 0, 2), ("H", 3, 0), ("H", 3, 2),
        ("H", 4, 1), ("H", 4, 3),
        ("V", 0, 4), ("V", 2, 4), ("V", 2, 3), ("V", 4, 4), ("V", 5, 0),
    ]
    for orientation, wr, wc in walls:
        engine.state.current_player = 1
        engine.state.walls_left[1] = 10
        engine._mask_valid = False
        action = h_wall_action(wr, wc) if orientation == "H" else v_wall_action(wr, wc)
        assert engine.is_legal(action), f"{orientation}({wr},{wc}) should be legal"
        assert pf.shortest_path(engine.state.h_walls, engine.state.v_walls, 40, 8) is not None
        engine.apply(action)

    # Sanity: the exit corridor still exists.
    path = pf.shortest_path(engine.state.h_walls, engine.state.v_walls, 40, 8)
    assert path is not None
    assert path[-1] // BOARD_SIZE == 8

    engine.state.current_player = 1
    engine.state.walls_left[1] = 10
    engine._mask_valid = False

    final = h_wall_action(6, 0)
    assert engine.state.h_walls[6, 1] == 0  # geometry alone would allow it
    assert engine.state.v_walls[6, 0] == 0
    assert not engine.is_legal(final)

    # A nearby wall that leaves the corridor open is still legal.
    assert engine.is_legal(h_wall_action(7, 0))


def test_total_block_rejected_for_both_players():
    """A wall that seals the last corridor edge is illegal for the mover."""
    st = State.initial()
    st.pos[0] = (8, 4)
    st.pos[1] = (1, 0)
    st.current_player = 1
    # A one-tile-wide vertical corridor down column 0, sealed at the top.
    st.h_walls[0, 0] = 1
    st.v_walls[1, 0] = 1
    st.v_walls[3, 0] = 1
    st.v_walls[5, 0] = 1
    st.v_walls[7, 1] = 1
    engine = BlocadeEngine(st)
    pf = Pathfinder()
    assert pf.shortest_path(st.h_walls, st.v_walls, 1 * 9 + 0, 8) is not None
    assert pf.shortest_path(st.h_walls, st.v_walls, 8 * 9 + 4, 0) is not None

    engine._mask_valid = False
    # Geometry is fine, but this cuts (4,0)-(5,0) and (4,1)-(5,1) while
    # V(3,0) blocks the only sideways escape at row 4.
    assert not engine.is_legal(h_wall_action(4, 0))
    # A wall further down that leaves the exit open is allowed.
    assert engine.is_legal(h_wall_action(7, 0))


def test_fast_path_matches_bruteforce_bfs_on_random_positions():
    """Every legal-wall decision must agree with a naive place-and-BFS check."""
    rng = np.random.default_rng(7)
    pf = Pathfinder()

    for game in range(12):
        engine = BlocadeEngine()
        # Wander into a nontrivial position with walls and pawn moves.
        for _ in range(30):
            if engine.state.done:
                break
            mask = engine.canonical_action_mask()
            action = int(rng.choice(np.flatnonzero(mask)))
            engine.step_canonical(action)
        if engine.state.done:
            continue

        st = engine.state
        mask = engine.legal_actions()
        h0 = st.h_walls
        v0 = st.v_walls
        start0 = int(st.pos[0, 0]) * 9 + int(st.pos[0, 1])
        start1 = int(st.pos[1, 0]) * 9 + int(st.pos[1, 1])
        assert pf.shortest_path(h0, v0, start0, 0) is not None
        assert pf.shortest_path(h0, v0, start1, 8) is not None

        has_walls = bool(st.walls_left[st.current_player] > 0)
        for orientation, offset, array in ((0, 12, h0), (1, 76, v0)):
            for wr in range(8):
                for wc in range(8):
                    action = offset + wr * 8 + wc
                    if not has_walls:
                        expected = False
                    elif array[wr, wc]:
                        expected = False
                    elif (h0[wr, wc] or v0[wr, wc]):
                        expected = False
                    elif orientation == 0:
                        expected = not (
                            (wc > 0 and h0[wr, wc - 1]) or (wc < 7 and h0[wr, wc + 1])
                        )
                    else:
                        expected = not (
                            (wr > 0 and v0[wr - 1, wc]) or (wr < 7 and v0[wr + 1, wc])
                        )

                    if expected:
                        hh = h0.copy()
                        vv = v0.copy()
                        if orientation == 0:
                            hh[wr, wc] = 1
                        else:
                            vv[wr, wc] = 1
                        expected = (
                            pf.shortest_path(hh, vv, start0, 0) is not None
                            and pf.shortest_path(hh, vv, start1, 8) is not None
                        )
                    assert bool(mask[action]) == expected, (
                        f"game {game}: action {action} orientation {orientation} "
                        f"({wr},{wc}) engine={mask[action]} brute={expected}"
                    )
