"""PettingZoo AEC environment (plus a parallel conversion factory)."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from ..core.constants import NUM_ACTIONS
from ..core.engine import BlocadeEngine
from ..render.visualizer import render_ascii


class BlocadePettingZooEnv(AECEnv):
    """Turn-based multi-agent environment.

    ``player_0`` is the bottom player (G) and ``player_1`` the top player (R).
    Each agent's observation is its own canonical ``(11, 9, 9)`` view and each
    action is a canonical action id, so one shared policy can control both
    seats.  The ``info["action_mask"]`` for an agent is all-false when it is not
    that agent's turn.
    """

    metadata = {
        "render_modes": ["ansi", "human"],
        "name": "blocade_v0",
        "is_parallelizable": True,
    }

    def __init__(self, max_ply: int = 200, render_mode: str | None = None):
        super().__init__()
        self.max_ply = int(max_ply)
        self.render_mode = render_mode
        self.possible_agents = ["player_0", "player_1"]
        self.agent_name_mapping = {"player_0": 0, "player_1": 1}
        self.engine = BlocadeEngine(max_ply=max_ply)

        obs_space = spaces.Box(low=-1.0, high=1.0, shape=(11, 9, 9), dtype=np.float32)
        act_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_spaces = {a: obs_space for a in self.possible_agents}
        self.action_spaces = {a: act_space for a in self.possible_agents}

    # ------------------------------------------------------------------
    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    def observe(self, agent: str) -> np.ndarray:
        return self.engine.observation(self.agent_name_mapping[agent])

    def action_mask(self, agent: str) -> np.ndarray:
        if self.engine.state.done:
            return np.zeros(NUM_ACTIONS, dtype=bool)
        player = self.agent_name_mapping[agent]
        if player != self.engine.state.current_player:
            return np.zeros(NUM_ACTIONS, dtype=bool)
        return self.engine.canonical_action_mask()

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.engine.reset()
        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self.agent_selection = self.agents[0]
        self._refresh_infos()

    def _refresh_infos(self) -> None:
        for agent in self.possible_agents:
            self.infos[agent] = {
                "action_mask": self.action_mask(agent),
                "ply": self.engine.state.ply,
                "winner": self.engine.state.winner,
                "current_player": self.engine.state.current_player,
            }

    def step(self, action: int):
        if not self.agents:
            raise RuntimeError("step() called after the episode ended")
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            self._was_dead_step(action)
            return

        actor = self.agent_selection
        actor_player = self.agent_name_mapping[actor]
        if actor_player != self.engine.state.current_player:
            raise RuntimeError(f"{actor} cannot act out of turn")

        _, reward, done, _ = self.engine.step_canonical(int(action))

        other = self.possible_agents[1 - actor_player]
        self.rewards = {a: 0.0 for a in self.possible_agents}
        self.rewards[actor] = float(reward)
        self.rewards[other] = -float(reward)

        if done:
            if self.engine.state.winner >= 0:
                self.terminations = {a: True for a in self.possible_agents}
            else:
                self.truncations = {a: True for a in self.possible_agents}
            self._accumulate_rewards()
            self._refresh_infos()
            self.agents = []
            return

        self._cumulative_rewards[actor] = 0.0
        self.agent_selection = other
        self._accumulate_rewards()
        self._refresh_infos()

    # ------------------------------------------------------------------
    def render(self):
        text = render_ascii(self.engine)
        if self.render_mode == "human":
            print(text)
        return text

    def close(self) -> None:
        return None


def parallel_env(**kwargs: Any):
    """Return the AEC environment wrapped in PettingZoo's parallel API."""
    from pettingzoo.utils.conversions import aec_to_parallel

    return aec_to_parallel(BlocadePettingZooEnv(**kwargs))


__all__ = ["BlocadePettingZooEnv", "parallel_env"]
