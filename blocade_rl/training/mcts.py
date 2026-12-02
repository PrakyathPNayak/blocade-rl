"""PUCT Monte Carlo Tree Search (AlphaZero style)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch.nn import functional as F

from ..core.constants import ACTION_REMAP, NUM_ACTIONS
from ..core.engine import BlocadeEngine
from .networks import PolicyValueNet


def _terminal_value(engine: BlocadeEngine) -> Optional[float]:
    if not engine.state.done:
        return None
    winner = engine.state.winner
    if winner < 0:
        return 0.0
    return 1.0 if winner == engine.state.current_player else -1.0


class MCTSNode:
    __slots__ = ("engine", "prior", "children", "visits", "value_sum")

    def __init__(self, engine: BlocadeEngine, prior: float = 1.0):
        self.engine = engine
        self.prior = float(prior)
        self.children: dict[int, "MCTSNode"] = {}
        self.visits = 0
        self.value_sum = 0.0

    @property
    def q(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / self.visits

    def select_child(self, c_puct: float) -> tuple[int, "MCTSNode"]:
        sqrt_total = math.sqrt(max(1, self.visits))
        best_action = -1
        best_child: MCTSNode | None = None
        best_score = -1e18
        for action, child in self.children.items():
            # Q is from the child's perspective, so negate for the parent.
            score = -child.q + c_puct * child.prior * sqrt_total / (1 + child.visits)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        assert best_child is not None
        return best_action, best_child


class MCTS:
    def __init__(
        self,
        net: PolicyValueNet,
        device: torch.device | str = "cpu",
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.net = net
        self.device = torch.device(device)
        self.c_puct = float(c_puct)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_epsilon = float(dirichlet_epsilon)
        self.rng = rng or np.random.default_rng()

    def _expand(self, node: MCTSNode) -> float:
        engine = node.engine
        term = _terminal_value(engine)
        if term is not None:
            return term

        mask_np = engine.canonical_action_mask()
        if not mask_np.any():
            return 0.0
        obs = engine.observation()
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask = torch.as_tensor(mask_np, dtype=torch.bool, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.net(x, mask)
            probs = F.softmax(logits, dim=-1)[0].detach().cpu().numpy()

        legal = np.flatnonzero(mask_np)
        for action in legal:
            action = int(action)
            child_engine = engine.clone()
            global_action = int(ACTION_REMAP[action]) if engine.state.current_player == 1 else action
            child_engine.apply(global_action)
            node.children[action] = MCTSNode(child_engine, float(probs[action]))
        return float(value.item())

    def _add_root_noise(self, root: MCTSNode) -> None:
        if not root.children:
            return
        actions = list(root.children)
        noise = self.rng.dirichlet([self.dirichlet_alpha] * len(actions))
        eps = self.dirichlet_epsilon
        for action, n in zip(actions, noise):
            child = root.children[action]
            child.prior = (1.0 - eps) * child.prior + eps * float(n)

    def search(
        self,
        engine: BlocadeEngine,
        num_simulations: int = 64,
        add_noise: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Run PUCT and return ``(canonical visit_counts, root_value)``."""
        root = MCTSNode(engine.clone(), 1.0)
        self._expand(root)
        if add_noise:
            self._add_root_noise(root)

        for _ in range(int(num_simulations)):
            node = root
            path = [node]
            while node.children:
                _, node = node.select_child(self.c_puct)
                path.append(node)

            value = self._expand(node)
            for current in reversed(path):
                current.visits += 1
                current.value_sum += value
                value = -value

        visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for action, child in root.children.items():
            visits[action] = child.visits
        root_value = 0.0 if root.visits == 0 else root.value_sum / root.visits
        return visits, root_value


class MCTSPlayer:
    """Greedy or temperature-sampled MCTS policy for evaluation/self-play."""

    def __init__(
        self,
        net: PolicyValueNet,
        simulations: int = 64,
        device: torch.device | str = "cpu",
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.mcts = MCTS(net, device=device, rng=rng)
        self.simulations = int(simulations)
        self.temperature = float(temperature)
        self.rng = rng or np.random.default_rng()

    def select_action(self, engine: BlocadeEngine) -> int:
        visits, _ = self.mcts.search(engine, self.simulations, add_noise=False)
        if visits.sum() <= 0:
            mask = engine.canonical_action_mask()
            return int(self.rng.choice(np.flatnonzero(mask))) if mask.any() else 0
        if self.temperature <= 1e-6:
            return int(np.argmax(visits))
        weights = visits.astype(np.float64) ** (1.0 / self.temperature)
        weights /= weights.sum()
        return int(self.rng.choice(len(weights), p=weights))

    __call__ = select_action


__all__ = ["MCTS", "MCTSNode", "MCTSPlayer"]
