"""Uniform legal-action baseline."""

from __future__ import annotations

import numpy as np


class RandomBot:
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def select_action(self, engine) -> int:
        """Return a canonical action for the engine's active player."""
        mask = engine.canonical_action_mask()
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            return 0
        return int(self.rng.choice(legal))

    __call__ = select_action
