"""Pawn movement, straight jumps, diagonal jumps and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from blocade_rl import BlocadeEngine
from blocade_rl.core import State


def make_engine(p0, p1, h=(), v=(), current_player=0, walls=(10, 10)):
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


def test_initial_legal_moves():
    engine = BlocadeEngine()
    mask = engine.legal_actions()
    assert mask[:12].nonzero()[0].tolist() == [0, 2, 3]  # N, W, E; S is off-board
    assert mask[12:76].all()
    assert mask[76:].all()
    assert mask.sum() == 3 + 128


def test_straight_jump_is_exclusive():
    engine = make_engine((4, 4), (3, 4))
    mask = engine.legal_actions()
    assert mask[4]
    assert not mask[0]
    assert not mask[8]
    assert not mask[9]

    engine.apply(4)
    assert tuple(engine.state.pos[0]) == (2, 4)


@pytest.mark.parametrize(
    "p0,p1,step,jump,target",
    [
        ((4, 4), (5, 4), 1, 5, (6, 4)),
        ((4, 4), (4, 3), 2, 6, (4, 2)),
        ((4, 4), (4, 5), 3, 7, (4, 6)),
    ],
)
def test_straight_jumps_all_directions(p0, p1, step, jump, target):
    engine = make_engine(p0, p1)
    mask = engine.legal_actions()
    assert mask[jump]
    assert not mask[step]
    engine.apply(jump)
    assert tuple(engine.state.pos[0]) == target


def test_diagonal_jump_when_wall_behind_opponent():
    # Opponent at (3, 4); H wall at (2, 4) sits directly behind them.
    engine = make_engine((4, 4), (3, 4), h=[(2, 4)])
    mask = engine.legal_actions()
    assert not mask[4]
    assert mask[8]  # NW -> (3, 3)
    assert mask[9]  # NE -> (3, 5)

    engine.apply(8)
    assert tuple(engine.state.pos[0]) == (3, 3)


def test_diagonal_jump_when_board_edge_behind_opponent():
    engine = make_engine((1, 4), (0, 4))
    mask = engine.legal_actions()
    assert not mask[4]  # would leave the board
    assert mask[8]
    assert mask[9]

    engine.apply(9)
    assert tuple(engine.state.pos[0]) == (0, 5)


def test_diagonal_jump_blocked_between_opponent_and_destination():
    # Straight jump blocked by H(2,4); NW additionally blocked by V(3,3).
    engine = make_engine((4, 4), (3, 4), h=[(2, 4)], v=[(3, 3)])
    mask = engine.legal_actions()
    assert not mask[4]
    assert not mask[8]
    assert mask[9]

    engine.apply(9)
    assert tuple(engine.state.pos[0]) == (3, 5)


def test_no_jump_when_wall_between_pawns():
    engine = make_engine((4, 4), (3, 4), h=[(3, 4)])
    mask = engine.legal_actions()
    assert not mask[0]  # direct step onto opponent is never legal
    assert not mask[4]
    assert not mask[8]
    assert not mask[9]


def test_trapped_opponent_has_no_diagonal_exit():
    # Opponent in the top-left corner with both escape diagonals walled.
    engine = make_engine((1, 1), (0, 1), v=[(0, 0), (0, 1)])
    mask = engine.legal_actions()
    assert not mask[0]
    assert not mask[4]
    assert not mask[8]
    assert not mask[9]


def test_south_diagonal_jump_actions():
    engine = make_engine((4, 4), (5, 4), h=[(5, 4)])
    mask = engine.legal_actions()
    assert not mask[5]
    assert mask[10]  # SW -> (5, 3)
    assert mask[11]  # SE -> (5, 5)


def test_win_reward_and_terminal_state():
    engine = make_engine((1, 4), (8, 8))
    reward, done = engine.apply(0)
    assert done
    assert reward == 1.0
    assert engine.state.winner == 0
    assert tuple(engine.state.pos[0]) == (0, 4)


def test_draw_at_max_ply():
    engine = make_engine((4, 4), (5, 4))
    engine.max_ply = 1
    reward, done = engine.apply(2)  # step west
    assert done
    assert reward == 0.0
    assert engine.state.winner == -1
    assert not engine.legal_actions().any()


def test_stepping_after_game_over_raises():
    from blocade_rl.core import GameOverError

    engine = make_engine((1, 4), (8, 8))
    engine.apply(0)
    with pytest.raises(GameOverError):
        engine.apply(0)


def test_action_mask_rejects_illegal_move():
    from blocade_rl.core import IllegalActionError

    engine = make_engine((4, 4), (3, 4))
    with pytest.raises(IllegalActionError):
        engine.apply(0)  # cannot step onto the opponent
