"""Environment API smoke tests."""

from __future__ import annotations

import numpy as np

from blocade_rl.envs import BlocadeGymEnv, BlocadePettingZooEnv


def test_gym_random_opponent_episode():
    env = BlocadeGymEnv(opponent="random", max_ply=30, seed=0)
    obs, info = env.reset()
    assert obs.shape == (11, 9, 9)
    assert info["action_mask"].shape == (140,)
    steps = 0
    while True:
        mask = info["action_mask"]
        action = int(np.flatnonzero(mask)[0])
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        assert obs.shape == (11, 9, 9)
        if terminated or truncated:
            break
        assert steps < 100
    assert steps > 0
    assert info["winner"] in (-1, 0, 1)


def test_gym_self_play_mode_uses_canonical_actions():
    env = BlocadeGymEnv(opponent="self", max_ply=20, seed=1)
    obs, info = env.reset()
    for _ in range(5):
        mask = info["action_mask"]
        action = int(np.flatnonzero(mask)[0])
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    assert obs.shape == (11, 9, 9)
    assert info["player"] in (0, 1)


def test_pettingzoo_aec_episode():
    env = BlocadePettingZooEnv(max_ply=25)
    env.reset(seed=0)
    assert env.agents == ["player_0", "player_1"]
    steps = 0
    while env.agents:
        agent = env.agent_selection
        mask = env.action_mask(agent)
        assert env.observe(agent).shape == (11, 9, 9)
        action = int(np.flatnonzero(mask)[0])
        env.step(action)
        steps += 1
        assert steps < 100
    assert steps > 0
    assert env.terminations["player_0"] or env.truncations["player_0"]
