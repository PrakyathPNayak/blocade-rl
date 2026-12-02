"""Blocade-RL: Quoridor/Blocade environment and self-play training suite."""

from .core import (
    ACTION_REMAP,
    BlocadeEngine,
    GameOverError,
    IllegalActionError,
    Pathfinder,
    State,
)

__version__ = "0.1.0"

__all__ = [
    "BlocadeEngine",
    "State",
    "Pathfinder",
    "IllegalActionError",
    "GameOverError",
    "ACTION_REMAP",
]
