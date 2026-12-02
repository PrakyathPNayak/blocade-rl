"""The JIT fast path must be bit-identical to the reference engine."""

from __future__ import annotations

import numpy as np
import pytest

from blocade_rl import BlocadeEngine
from blocade_rl.core.accelerated import NUMBA_AVAILABLE

pytestmark = pytest.mark.skipif(not NUMBA_AVAILABLE, reason="numba is not installed")


def test_jit_matches_reference_on_random_play():
    rng = np.random.default_rng(123)
    for game in range(20):
        engine = BlocadeEngine(use_numba=True)
        for _ in range(35):
            if engine.state.done:
                break
            mask = engine.canonical_action_mask()
            engine.step_canonical(int(rng.choice(np.flatnonzero(mask))))

        jit = BlocadeEngine(engine.state, use_numba=True)
        ref = BlocadeEngine(engine.state, use_numba=False)
        jit.legal_actions()
        ref.legal_actions()
        assert np.array_equal(jit.legal_actions(), ref.legal_actions()), f"game {game}"
        for player in (0, 1, None):
            a = jit.observation(player)
            b = ref.observation(player)
            assert np.array_equal(a, b), f"game {game} player {player}"


def test_jit_terminal_and_no_walls():
    engine = BlocadeEngine(use_numba=True)
    engine.state.walls_left[:] = 0
    engine._mask_valid = False
    engine._canonical_valid = False
    ref = BlocadeEngine(engine.state, use_numba=False)
    assert np.array_equal(engine.legal_actions(), ref.legal_actions())
    assert np.array_equal(engine.observation(), ref.observation())
