"""Gymnasium single-agent wrapper with scripted or self-play opponents."""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..bots import RandomBot, ShortestPathBot
from ..core.constants import NUM_ACTIONS, NUM_MOVE_ACTIONS
from ..core.engine import BlocadeEngine
from ..render.visualizer import render_ascii


class BlocadeGymEnv(gym.Env):
    """Gymnasium environment for Quoridor/Blocade.

    ``opponent`` accepts:

    * ``"random"``        - :class:`RandomBot`
    * ``"shortest_path"`` - :class:`ShortestPathBot`
    * ``"self"``          - no automatic opponent.  Each ``step`` consumes one
      ply and the shared policy acts for whichever player is to move.  Rewards
      are from the acting player's perspective, so this mode is suitable for
      PPO-style alternating self-play.
    * a callable / object with ``select_action(engine) -> canonical action``.

    Observations are always canonical ``(11, 9, 9)`` tensors.  In opponent
    modes the learning agent is Player 0 and the observation is Player 0's
    canonical view.  In ``"self"`` mode the observation belongs to the player
    to move.  Actions are canonical action ids.
    """

    metadata = {"render_modes": ["ansi", "human"], "name": "Blocade-v0"}

    def __init__(
        self,
        opponent: str | Callable[[Any], int] | Any = "random",
        reward_shaping: bool = False,
        shaping_coef: float = 0.01,
        gamma: float = 0.99,
        max_ply: int = 200,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.engine = BlocadeEngine(max_ply=max_ply)
        self.reward_shaping = bool(reward_shaping)
        self.shaping_coef = float(shaping_coef)
        self.gamma = float(gamma)
        self.render_mode = render_mode
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(11, 9, 9), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self.self_play = False
        if isinstance(opponent, str):
            if opponent == "self":
                self.self_play = True
                self.opponent = None
            elif opponent == "random":
                self.opponent = RandomBot(seed)
            elif opponent in ("shortest_path", "shortestpath", "heuristic"):
                self.opponent = ShortestPathBot(seed)
            else:
                raise ValueError(f"unknown opponent {opponent!r}")
        elif opponent is None:
            self.self_play = True
            self.opponent = None
        else:
            self.opponent = opponent

        self._phi = 0.0
        self._episode_steps = 0

    # ------------------------------------------------------------------
    def _opponent_action(self) -> int:
        if hasattr(self.opponent, "select_action"):
            return int(self.opponent.select_action(self.engine))
        return int(self.opponent(self.engine))

    def _potential(self) -> float:
        st = self.engine.state
        pf = self.engine.pf
        d0 = pf.shortest_distance(
            st.h_walls, st.v_walls, int(st.pos[0, 0]) * 9 + int(st.pos[0, 1]), 0
        )
        d1 = pf.shortest_distance(
            st.h_walls, st.v_walls, int(st.pos[1, 0]) * 9 + int(st.pos[1, 1]), 8
        )
        if d0 < 0 or d1 < 0:
            return 0.0
        return (d1 - d0) / 81.0

    def _agent_obs(self) -> np.ndarray:
        if self.self_play:
            return self.engine.observation()
        return self.engine.observation(0)

    def _agent_mask(self) -> np.ndarray:
        if self.self_play:
            return self.engine.canonical_action_mask()
        if self.engine.state.current_player != 0:
            return np.zeros(NUM_ACTIONS, dtype=bool)
        mask = self.engine.canonical_action_mask()
        return mask

    def _info(self, player: int | None = None) -> dict[str, Any]:
        return {
            "action_mask": self._agent_mask(),
            "player": self.engine.state.current_player if player is None else player,
            "ply": self.engine.state.ply,
            "winner": self.engine.state.winner,
            "walls_left": self.engine.state.walls_left.copy(),
        }

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._seed = seed
            self._rng = np.random.default_rng(seed)
            if isinstance(self.opponent, RandomBot):
                self.opponent = RandomBot(seed)
            elif isinstance(self.opponent, ShortestPathBot):
                self.opponent = ShortestPathBot(seed)
        self.engine.reset()
        self._episode_steps = 0
        self._phi = self._potential() if self.reward_shaping else 0.0
        return self._agent_obs(), self._info()

    def step(self, action: int):
        if self.engine.state.done:
            raise RuntimeError("step() called on a finished episode; call reset()")

        shaping_before = self._phi if self.reward_shaping else 0.0

        if self.self_play:
            actor = self.engine.state.current_player
            _, reward, done, _ = self.engine.step_canonical(int(action))
            if self.reward_shaping and not done:
                self._phi = self._potential()
                reward += self.shaping_coef * (self.gamma * self._phi - shaping_before)
            self._episode_steps += 1
            obs = self._agent_obs()
            info = self._info(player=actor)
            return obs, float(reward), bool(done), False, info

        # Agent is Player 0.
        if self.engine.state.current_player != 0:
            raise RuntimeError("environment is not on the agent's turn")
        _, reward, done, _ = self.engine.step_canonical(int(action))
        reward = float(reward)

        if not done:
            opponent_action = self._opponent_action()
            _, opp_reward, done, _ = self.engine.step_canonical(int(opponent_action))
            if opp_reward:
                reward = -float(opp_reward)

        self._episode_steps += 1
        if self.reward_shaping:
            if done:
                self._phi = 0.0
            else:
                self._phi = self._potential()
                reward += self.shaping_coef * (self.gamma * self._phi - shaping_before)

        truncated = bool(done and self.engine.state.winner == -1)
        terminated = bool(done and not truncated)
        info = self._info(player=0)
        return self._agent_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def render(self):
        text = render_ascii(self.engine)
        if self.render_mode == "human":
            print(text)
        return text

    def close(self) -> None:
        return None


__all__ = ["BlocadeGymEnv"]
