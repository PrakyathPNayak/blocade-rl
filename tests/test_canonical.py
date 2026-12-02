"""Canonical 180-degree symmetry tests."""

from __future__ import annotations

import numpy as np

from blocade_rl import BlocadeEngine
from blocade_rl.core import State
from blocade_rl.core.constants import ACTION_REMAP, NUM_ACTIONS


def assert_states_mirror(left: State, right: State) -> None:
    """Assert ``right == mirror(left)`` bit-exactly."""
    expected = left.mirrored()
    assert np.array_equal(expected.pos, right.pos)
    assert np.array_equal(expected.walls_left, right.walls_left)
    assert np.array_equal(expected.h_walls, right.h_walls)
    assert np.array_equal(expected.v_walls, right.v_walls)
    assert expected.current_player == right.current_player
    assert expected.ply == right.ply
    assert expected.done == right.done
    assert expected.winner == right.winner


def test_action_remap_is_an_involution():
    a = np.arange(NUM_ACTIONS)
    assert np.array_equal(ACTION_REMAP[ACTION_REMAP], a)
    assert set(ACTION_REMAP.tolist()) == set(range(NUM_ACTIONS))


def test_observation_symmetry_after_random_play():
    rng = np.random.default_rng(3)
    engine = BlocadeEngine()
    for _ in range(40):
        if engine.state.done:
            break
        mask = engine.canonical_action_mask()
        engine.step_canonical(int(rng.choice(np.flatnonzero(mask))))

    mirrored = BlocadeEngine(engine.state.mirrored())
    for player in (0, 1):
        o1 = engine.observation(player)
        o2 = mirrored.observation(1 - player)
        assert np.array_equal(o1, o2), f"observation mismatch for player {player}"


def test_canonical_masks_match_mirrored_engine():
    rng = np.random.default_rng(11)
    engine = BlocadeEngine()
    for _ in range(20):
        if engine.state.done:
            break
        mirrored = BlocadeEngine(engine.state.mirrored())
        assert np.array_equal(
            engine.canonical_action_mask(), mirrored.canonical_action_mask()
        )
        mask = engine.canonical_action_mask()
        action = int(rng.choice(np.flatnonzero(mask)))
        _, r1, d1, _ = engine.step_canonical(action)
        _, r2, d2, _ = mirrored.step_canonical(action)
        assert r1 == r2
        assert d1 == d2
        assert_states_mirror(engine.state, mirrored.state)


def test_canonical_transitions_are_bit_exact_for_all_actions():
    """For every legal canonical action the two perspectives agree exactly."""
    st = State.initial()
    st.pos[0] = (5, 3)
    st.pos[1] = (2, 6)
    st.current_player = 0
    st.walls_left[:] = (7, 9)
    st.h_walls[4, 4] = 1
    st.v_walls[3, 2] = 1

    base = BlocadeEngine(st)
    mask = base.canonical_action_mask()
    for action in np.flatnonzero(mask):
        action = int(action)
        engine = BlocadeEngine(st)
        mirrored = BlocadeEngine(st.mirrored())
        obs1, r1, d1, info1 = engine.step_canonical(action)
        obs2, r2, d2, info2 = mirrored.step_canonical(action)
        assert r1 == r2
        assert d1 == d2
        assert_states_mirror(engine.state, mirrored.state)
        assert np.array_equal(obs1, obs2)
        assert np.array_equal(info1["action_mask"], info2["action_mask"])


def test_canonical_playout_stays_symmetric():
    rng = np.random.default_rng(1234)
    engine = BlocadeEngine()
    mirrored = BlocadeEngine(engine.state.mirrored())

    for _ in range(200):
        if engine.state.done:
            break
        mask = engine.canonical_action_mask()
        assert np.array_equal(mask, mirrored.canonical_action_mask())
        action = int(rng.choice(np.flatnonzero(mask)))
        obs1, r1, d1, _ = engine.step_canonical(action)
        obs2, r2, d2, _ = mirrored.step_canonical(action)
        assert r1 == r2 and d1 == d2
        assert np.array_equal(obs1, obs2)
        assert_states_mirror(engine.state, mirrored.state)

    assert engine.state.done == mirrored.state.done
    if engine.state.done:
        if engine.state.winner >= 0:
            assert mirrored.state.winner == 1 - engine.state.winner
        else:
            assert mirrored.state.winner == -1


def test_player_zero_observation_matches_global_transform():
    st = State.initial()
    st.pos[0] = (6, 2)
    st.pos[1] = (1, 7)
    st.h_walls[2, 5] = 1
    st.v_walls[0, 1] = 1
    st.walls_left[:] = (6, 8)
    engine = BlocadeEngine(st)
    obs = engine.observation(0)
    assert obs[0, 6, 2] == 1.0
    assert obs[1, 1, 7] == 1.0
    assert obs[2, 2, 5] == 1.0
    assert obs[3, 0, 1] == 1.0

    obs1 = engine.observation(1)
    assert obs1[0, 8 - 1, 8 - 7] == 1.0  # mirrored opponent
    assert obs1[1, 8 - 6, 8 - 2] == 1.0  # mirrored self
    assert obs1[2, 7 - 2, 7 - 5] == 1.0
    assert obs1[3, 7 - 0, 7 - 1] == 1.0
