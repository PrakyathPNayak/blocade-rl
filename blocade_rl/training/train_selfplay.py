"""Vectorized self-play training: Masked PPO or AlphaZero-style MCTS.

Examples
--------
PPO self-play against itself, evaluating against the shortest-path heuristic::

    python -m blocade_rl.training.train_selfplay --algo ppo \
        --iterations 200 --num-envs 32 --games-per-iter 64 \
        --eval-every 10 --eval-games 50 --opponent shortest_path

AlphaZero-style MCTS self-play::

    python -m blocade_rl.training.train_selfplay --algo alphazero \
        --simulations 64 --games-per-iter 8 --iterations 100

The ``>99% vs RandomBot`` / ``>80% vs ShortestPathBot`` acceptance targets
require substantial training time and are not pre-trained in this repository;
the evaluation loop and checkpointing below are what produce those numbers.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from ..bots import RandomBot, ShortestPathBot
from ..core.constants import NUM_ACTIONS
from ..core.engine import BlocadeEngine
from .mcts import MCTS
from .networks import PolicyValueNet


@dataclass
class TrainConfig:
    algo: str = "ppo"
    iterations: int = 100
    num_envs: int = 16
    games_per_iter: int = 32
    max_ply: int = 200
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    grad_clip: float = 1.0
    eval_every: int = 10
    eval_games: int = 20
    opponent: str = "random"
    simulations: int = 64
    temperature: float = 1.0
    save_dir: str = "checkpoints"
    device: str = "auto"
    seed: int = 0
    channels: int = 64
    blocks: int = 4
    load: str | None = None


@dataclass
class Transition:
    obs: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float
    reward: float = 0.0
    advantage: float = 0.0
    returns: float = 0.0


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _batch_policy_act(
    net: PolicyValueNet,
    obs_batch: np.ndarray,
    mask_batch: np.ndarray,
    device: torch.device,
    temperature: float,
    generator: torch.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask_batch, dtype=torch.bool, device=device)
    with torch.no_grad():
        logits, values = net(x, mask)
        log_probs = F.log_softmax(logits, dim=-1)
        if temperature <= 1e-6:
            actions = logits.argmax(dim=-1)
        else:
            probs = log_probs.exp()
            actions = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        chosen_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    return (
        actions.detach().cpu().numpy(),
        chosen_logp.detach().cpu().numpy(),
        values.detach().cpu().numpy(),
        logits.detach().cpu().numpy(),
    )


def compute_gae(trajectory: list[Transition], gamma: float, lam: float) -> None:
    """Alternating-perspective GAE for a two-player zero-sum game."""
    n = len(trajectory)
    if n == 0:
        return
    gae = 0.0
    for t in range(n - 1, -1, -1):
        next_value = 0.0 if t == n - 1 else -trajectory[t + 1].value
        delta = trajectory[t].reward + gamma * next_value - trajectory[t].value
        gae = delta + gamma * lam * (-gae)
        trajectory[t].advantage = gae
        trajectory[t].returns = gae + trajectory[t].value


def collect_ppo(
    cfg: TrainConfig,
    net: PolicyValueNet,
    device: torch.device,
    rng: np.random.Generator,
) -> list[Transition]:
    """Run ``num_envs`` games in lockstep with batched network inference."""
    engines = [BlocadeEngine(max_ply=cfg.max_ply) for _ in range(cfg.num_envs)]
    trajectories: list[list[Transition]] = [[] for _ in range(cfg.num_envs)]
    active = list(range(cfg.num_envs))
    completed = 0
    buffer: list[Transition] = []
    torch_gen = torch.Generator(device=device).manual_seed(int(rng.integers(0, 2**31 - 1)))

    while completed < cfg.games_per_iter:
        if not active:
            active = list(range(cfg.num_envs))
            engines = [BlocadeEngine(max_ply=cfg.max_ply) for _ in range(cfg.num_envs)]
            trajectories = [[] for _ in range(cfg.num_envs)]

        obs_batch = np.stack([engines[i].observation() for i in active])
        mask_batch = np.stack([engines[i].canonical_action_mask() for i in active])
        actions, logps, values, _ = _batch_policy_act(
            net, obs_batch, mask_batch, device, cfg.temperature, torch_gen
        )

        for j, i in enumerate(list(active)):
            engine = engines[i]
            transition = Transition(
                obs=obs_batch[j],
                mask=mask_batch[j],
                action=int(actions[j]),
                logp=float(logps[j]),
                value=float(values[j]),
            )
            _, reward, done, _ = engine.step_canonical(int(actions[j]))
            transition.reward = float(reward)
            trajectories[i].append(transition)

            if done:
                compute_gae(trajectories[i], cfg.gamma, cfg.gae_lambda)
                buffer.extend(trajectories[i])
                completed += 1
                if completed >= cfg.games_per_iter:
                    active.remove(i)
                else:
                    engines[i] = BlocadeEngine(max_ply=cfg.max_ply)
                    trajectories[i] = []

    return buffer


def ppo_update(
    net: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    buffer: list[Transition],
    cfg: TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    obs = torch.as_tensor(np.stack([t.obs for t in buffer]), dtype=torch.float32, device=device)
    masks = torch.as_tensor(np.stack([t.mask for t in buffer]), dtype=torch.bool, device=device)
    actions = torch.as_tensor([t.action for t in buffer], dtype=torch.long, device=device)
    old_logp = torch.as_tensor([t.logp for t in buffer], dtype=torch.float32, device=device)
    returns = torch.as_tensor([t.returns for t in buffer], dtype=torch.float32, device=device)
    advantages = torch.as_tensor([t.advantage for t in buffer], dtype=torch.float32, device=device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = len(buffer)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "updates": 0}
    for _ in range(cfg.epochs):
        perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=device)
        for start in range(0, n, cfg.minibatch):
            idx = perm[start:start + cfg.minibatch]
            logits, values = net(obs[idx], masks[idx])
            log_probs = F.log_softmax(logits, dim=-1)
            new_logp = log_probs.gather(1, actions[idx].unsqueeze(1)).squeeze(1)
            ratio = (new_logp - old_logp[idx]).exp()
            adv = advantages[idx]
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = F.mse_loss(values, returns[idx])
            entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimizer.step()

            stats["policy_loss"] += float(policy_loss.item())
            stats["value_loss"] += float(value_loss.item())
            stats["entropy"] += float(entropy.item())
            stats["updates"] += 1

    for key in ("policy_loss", "value_loss", "entropy"):
        stats[key] /= max(1, stats["updates"])
    stats["samples"] = n
    return stats


# ---------------------------------------------------------------------------
# AlphaZero-style MCTS self-play
# ---------------------------------------------------------------------------
def collect_alphazero(
    cfg: TrainConfig,
    net: PolicyValueNet,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mcts = MCTS(net, device=device, rng=rng)
    all_obs: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_pi: list[np.ndarray] = []
    all_z: list[float] = []

    for _ in range(cfg.games_per_iter):
        engine = BlocadeEngine(max_ply=cfg.max_ply)
        history: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        while not engine.state.done:
            visits, _ = mcts.search(engine, cfg.simulations, add_noise=True)
            total = visits.sum()
            if total > 0:
                pi = visits / total
            else:
                mask = engine.canonical_action_mask()
                pi = mask.astype(np.float32) / max(1, mask.sum())
            mask = engine.canonical_action_mask()
            obs = engine.observation()
            player = engine.state.current_player
            history.append((obs, mask, pi, player))

            if cfg.temperature <= 1e-6 or total <= 0:
                action = int(np.argmax(pi))
            else:
                weights = pi.astype(np.float64) ** (1.0 / cfg.temperature)
                weights /= weights.sum()
                action = int(rng.choice(len(weights), p=weights))
            engine.step_canonical(action)

        winner = engine.state.winner
        for obs, mask, pi, player in history:
            z = 0.0 if winner < 0 else (1.0 if winner == player else -1.0)
            all_obs.append(obs)
            all_masks.append(mask)
            all_pi.append(pi.astype(np.float32))
            all_z.append(z)

    return (
        np.stack(all_obs),
        np.stack(all_masks),
        np.stack(all_pi),
        np.asarray(all_z, dtype=np.float32),
    )


def alphazero_update(
    net: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cfg: TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    obs_np, mask_np, pi_np, z_np = data
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    masks = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    pi = torch.as_tensor(pi_np, dtype=torch.float32, device=device)
    z = torch.as_tensor(z_np, dtype=torch.float32, device=device)

    n = len(obs)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "updates": 0, "samples": n}
    for _ in range(cfg.epochs):
        perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=device)
        for start in range(0, n, cfg.minibatch):
            idx = perm[start:start + cfg.minibatch]
            logits, values = net(obs[idx], masks[idx])
            log_probs = F.log_softmax(logits, dim=-1)
            policy_loss = -(pi[idx] * log_probs).sum(dim=-1).mean()
            value_loss = F.mse_loss(values, z[idx])
            loss = policy_loss + cfg.value_coef * value_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimizer.step()

            stats["policy_loss"] += float(policy_loss.item())
            stats["value_loss"] += float(value_loss.item())
            stats["updates"] += 1

    stats["policy_loss"] /= max(1, stats["updates"])
    stats["value_loss"] /= max(1, stats["updates"])
    return stats


# ---------------------------------------------------------------------------
# Evaluation and checkpoints
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_action(net: PolicyValueNet, engine: BlocadeEngine, device: torch.device) -> int:
    mask_np = engine.canonical_action_mask()
    if not mask_np.any():
        return 0
    obs = engine.observation()
    x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device).unsqueeze(0)
    logits, _ = net(x, mask)
    return int(logits.argmax(dim=-1).item())


def evaluate(
    net: PolicyValueNet,
    opponent: str,
    games: int,
    max_ply: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    wins = losses = draws = 0
    for game in range(games):
        if opponent == "random":
            bot = RandomBot(seed + game)
        elif opponent == "shortest_path":
            bot = ShortestPathBot(seed + game)
        else:
            raise ValueError(f"unknown evaluation opponent {opponent!r}")

        engine = BlocadeEngine(max_ply=max_ply)
        net_player = game % 2
        while not engine.state.done:
            if engine.state.current_player == net_player:
                action = greedy_action(net, engine, device)
            else:
                action = bot.select_action(engine)
            engine.step_canonical(int(action))

        winner = engine.state.winner
        if winner < 0:
            draws += 1
        elif winner == net_player:
            wins += 1
        else:
            losses += 1

    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(1, games),
        "non_loss_rate": (wins + draws) / max(1, games),
    }


def save_checkpoint(
    path: str,
    net: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    iteration: int,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": dataclasses.asdict(cfg),
            "iteration": iteration,
        },
        path,
    )


def load_checkpoint(path: str, net: PolicyValueNet, optimizer: torch.optim.Optimizer | None = None) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return int(payload.get("iteration", 0))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def train(cfg: TrainConfig) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = resolve_device(cfg.device)
    net = PolicyValueNet(channels=cfg.channels, blocks=cfg.blocks).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    start_iteration = 0
    if cfg.load:
        start_iteration = load_checkpoint(cfg.load, net, optimizer)
        print(f"resumed from {cfg.load} at iteration {start_iteration}")

    os.makedirs(cfg.save_dir, exist_ok=True)
    print(json.dumps(dataclasses.asdict(cfg), indent=2))
    print(f"device={device} parameters={sum(p.numel() for p in net.parameters()):,}")

    for iteration in range(start_iteration + 1, cfg.iterations + 1):
        t0 = time.perf_counter()
        net.train()
        if cfg.algo == "ppo":
            buffer = collect_ppo(cfg, net, device, rng)
            stats = ppo_update(net, optimizer, buffer, cfg, device, rng)
        elif cfg.algo == "alphazero":
            data = collect_alphazero(cfg, net, device, rng)
            stats = alphazero_update(net, optimizer, data, cfg, device, rng)
        else:
            raise ValueError(f"unknown algo {cfg.algo!r}")
        elapsed = time.perf_counter() - t0
        print(
            f"iter {iteration:4d} | {stats.get('samples', 0):6d} samples | "
            f"pi {stats['policy_loss']:.4f} | v {stats['value_loss']:.4f} | "
            f"{elapsed:.1f}s"
        )

        if iteration % cfg.eval_every == 0 or iteration == cfg.iterations:
            net.eval()
            metrics = evaluate(
                net, cfg.opponent, cfg.eval_games, cfg.max_ply, device, cfg.seed + iteration
            )
            metrics["iteration"] = iteration
            print("eval:", json.dumps(metrics))
            ckpt = os.path.join(cfg.save_dir, f"{cfg.algo}_iter_{iteration:05d}.pt")
            save_checkpoint(ckpt, net, optimizer, cfg, iteration)
            save_checkpoint(os.path.join(cfg.save_dir, f"{cfg.algo}_latest.pt"), net, optimizer, cfg, iteration)
            print(f"saved {ckpt}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainConfig()
    parser.add_argument("--algo", choices=["ppo", "alphazero"], default=defaults.algo)
    parser.add_argument("--iterations", type=int, default=defaults.iterations)
    parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
    parser.add_argument("--games-per-iter", type=int, default=defaults.games_per_iter)
    parser.add_argument("--max-ply", type=int, default=defaults.max_ply)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--minibatch", type=int, default=defaults.minibatch)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--gae-lambda", type=float, default=defaults.gae_lambda)
    parser.add_argument("--clip", type=float, default=defaults.clip)
    parser.add_argument("--entropy-coef", type=float, default=defaults.entropy_coef)
    parser.add_argument("--value-coef", type=float, default=defaults.value_coef)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--eval-games", type=int, default=defaults.eval_games)
    parser.add_argument("--opponent", choices=["random", "shortest_path"], default=defaults.opponent)
    parser.add_argument("--simulations", type=int, default=defaults.simulations)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--save-dir", default=defaults.save_dir)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--channels", type=int, default=defaults.channels)
    parser.add_argument("--blocks", type=int, default=defaults.blocks)
    parser.add_argument("--load", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig(**vars(args))
    train(cfg)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
