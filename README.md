# Blocade-RL

A headless, high-throughput **Quoridor / Blocade** environment and self-play
training suite for reinforcement learning. The engine implements the full rules
(orthogonal movement, straight and diagonal jumps, wall geometry, and the
"no player may ever be walled off" invariant) behind a fixed 140-action discrete
space with action masks, canonical 180-degree board symmetry, and a compact
11-channel observation tensor.

```text
                    9x9 tiles                8x8 wall anchors
              row 0  = Player 1 goal       H at (wr, wc) blocks
              row 8  = Player 0 goal         (wr,wc)-(wr+1,wc) and
              P0 starts (8,4), 10 walls       (wr,wc+1)-(wr+1,wc+1)
              P1 starts (0,4), 10 walls     V at (wr, wc) blocks
                                              (wr,wc)-(wr,wc+1) and
                                              (wr+1,wc)-(wr+1,wc+1)
```

## Features

- **Exact rules engine** with a bitboard/edge representation, BFS path
  validation, and rejection of any wall that disconnects either pawn.
- **Fixed action space** `Discrete(140)`: 12 pawn actions (4 steps, 4 straight
  jumps, 4 diagonal jumps), 64 horizontal walls, 64 vertical walls. Every action
  has a context-free destination/placement, so a static mask is sufficient.
- **Canonical self-play**: observations are always from the player-to-move's
  perspective (acting as the bottom player), with an involutive action remap for
  Player 1.
- **11x9x9 observation** with pawn planes, walls, remaining-wall planes, both
  shortest-path distance maps, both legal-wall masks, and normalized ply.
- **Fast wall legality**: vectorized geometry plus a shortest-path fast path,
  a three-edge-disjoint-route sufficient check, bitboard flood fills, and an
  optional Numba backend for the full mask and observation.
- **Gymnasium** single-agent wrapper (`self`, `random`, `shortest_path`, or a
  custom bot), and a **PettingZoo AEC** multi-agent wrapper with a parallel
  conversion factory.
- **Baselines**: `RandomBot` and `ShortestPathBot` (BFS movement, greedy wall
  blocking).
- **Training**: masked actor-critic ResNet, PUCT MCTS, vectorized PPO self-play
  and AlphaZero-style MCTS self-play, evaluation against baselines, and
  checkpoint save/resume.
- **ASCII/Unicode renderer** and an optional Matplotlib board export.

## Install

```bash
cd blocade-rl
python -m pip install -e ".[train,dev,accelerate]"
```

`numba` is optional; without it the engine falls back to pure Python/NumPy.
`torch` is only needed for `blocade_rl.training`. `pygame` is not required (the
Matplotlib exporter is the optional visual backend).

## Quick start

```python
import numpy as np
from blocade_rl import BlocadeEngine

engine = BlocadeEngine()
obs = engine.observation()                 # (11, 9, 9) float32, canonical
mask = engine.canonical_action_mask()      # (140,) bool
action = int(np.flatnonzero(mask)[0])
obs, reward, done, info = engine.step_canonical(action)
print(engine.state, info["winner"])
```

`step_canonical` accepts action ids in the acting player's canonical frame.
`step` / `apply` accept global action ids. Rewards are returned from the acting
player's perspective (`+1` win, `-1` loss, `0` otherwise or draw).

### Gymnasium

```python
from blocade_rl.envs import BlocadeGymEnv

env = BlocadeGymEnv(opponent="shortest_path", max_ply=200, seed=0)
obs, info = env.reset()
while True:
    action = int(info["action_mask"].argmax())
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

`opponent="self"` disables the automatic opponent and consumes one ply per
`step`; both seats are controlled by the caller and rewards are from the acting
player's perspective. Observations are always canonical.

### PettingZoo

```python
from blocade_rl.envs import BlocadePettingZooEnv, parallel_env

env = BlocadePettingZooEnv(max_ply=200)
env.reset(seed=0)
while env.agents:
    agent = env.agent_selection
    mask = env.action_mask(agent)
    env.step(int(mask.argmax()))

# Optional parallel API wrapper:
# penv = parallel_env(max_ply=200)
```

Each agent's observation is its own canonical view and its action space is the
canonical 140-action space, so one shared policy can play either seat.

## Rules and encoding

### Action space (140)

| Ids | Count | Meaning |
|---|---|---|
| `0..3` | 4 | Steps: N, S, W, E |
| `4..7` | 4 | Straight jumps: NN, SS, WW, EE |
| `8..11` | 4 | Diagonal jumps: NW, NE, SW, SE |
| `12..75` | 64 | Horizontal wall at `(wr, wc)`, id `12 + wr*8 + wc` |
| `76..139` | 64 | Vertical wall at `(wr, wc)`, id `76 + wr*8 + wc` |

The original specification's section header mentioned 137 actions but its final
mapping and explicit conclusion specify `12 + 64 + 64 = 140`; this implementation
uses **140**, which is the only count consistent with the two 64-anchor wall
grids.

### Jump rules

For each cardinal direction, if the adjacent tile is open and holds the
opponent:

1. If the tile directly behind the opponent is on-board and open, only the
   straight jump is legal.
2. Otherwise (wall or board edge behind the opponent), the two perpendicular
   diagonal destinations are legal when their edge from the opponent is open.

### Wall legality

A wall is legal iff the player has inventory, anchors do not overlap or cross,
and after tentatively placing it both players still have a path to their goal
row. Overlap/crossing is checked vectorized; path preservation uses a
shortest-path fast path, an exact three-edge-disjoint-route shortcut, and
bitboard BFS fallbacks.

## Observation tensor `(11, 9, 9)`

| Channel | Contents |
|---|---|
| 0 | active player's pawn |
| 1 | opponent's pawn |
| 2 | horizontal walls |
| 3 | vertical walls |
| 4 | `my_walls / 10` |
| 5 | `opp_walls / 10` |
| 6 | distance from every tile to my goal row, `d/81` or `-1` |
| 7 | distance from every tile to opponent's goal row, `d/81` or `-1` |
| 8 | legal horizontal wall anchors |
| 9 | legal vertical wall anchors |
| 10 | `min(ply/200, 1)` |

Under Player 1's canonical view, tiles map `(r,c) -> (8-r,8-c)`, wall anchors
`(wr,wc) -> (7-wr,7-wc)` with H/V unchanged, and the players' wall counts are
swapped. The action mapping is `ACTION_REMAP`, an involution.

## Performance

Measured on this machine (Python 3.12, NumPy 2.4.6, Numba 0.68.1, single CPU
core for the engine; no GPU vectorization):

| Measurement | Numba backend | Pure Python fallback |
|---|---:|---:|
| Uncached action mask (mean) | **14.1 µs** | 188.7 µs |
| Raw engine transitions | **77,504 plies/s** | 23,608 plies/s |
| Full steps incl. observation | **45,818 plies/s** | 8,744 plies/s |
| Random games/s | 449 | 138 |

Run it yourself:

```bash
python -m tests.benchmark_sps --games 300
python -m tests.benchmark_sps --games 100 --no-numba
```

The raw transition target of >50k plies/s is met on this CPU. Full steps with
the 11-channel tensor are ~46k plies/s. The >500k "vectorized" target from the
specification would require a separate batch/JAX/GPU engine; PPO here batches
network inference across games but does not batch the board simulator, so that
number is **not** claimed.

## Training

Plain PPO self-play:

```bash
python -m blocade_rl.training.train_selfplay \
  --algo ppo --iterations 200 --num-envs 32 --games-per-iter 64 \
  --eval-every 10 --eval-games 50 --opponent shortest_path
```

AlphaZero-style MCTS self-play:

```bash
python -m blocade_rl.training.train_selfplay \
  --algo alphazero --simulations 64 --games-per-iter 8 --iterations 100
```

Checkpoints are written to `checkpoints/`; resume with `--load path.pt`. The
evaluator reports `win_rate`, `losses`, and `draws`, alternating the network
between Player 0 and Player 1 against `random` or `shortest_path`.

The pipeline (collection, GAE with alternating perspectives, masked PPO update,
MCTS expansion/backup, AlphaZero targets, evaluation, checkpointing) is
smoke-tested end-to-end. The acceptance targets of **>99% vs RandomBot** and
**>80% vs ShortestPathBot** require substantial training time; no pre-trained
weights are included and those rates are not claimed here.

## Tests

```bash
python -m pytest
```

The suite covers straight jumps, wall-backed and edge-backed diagonal jumps,
blocked diagonals, wall overlap/crossing, inventory, the winding-corridor
("spiral trap") accept/final-seal-reject scenario, total-block rejection,
fast-path vs brute-force legality on random positions, bit-exact canonical
symmetry, JIT/reference equivalence, and both environment APIs.

## Repository layout

```text
blocade-rl/
├── LICENSE
├── README.md
├── pyproject.toml
├── blocade_rl/
│   ├── core/          # constants, state, bitboard pathfinding, engine, JIT
│   ├── envs/          # Gymnasium + PettingZoo wrappers
│   ├── bots/          # random and shortest-path baselines
│   ├── training/      # networks, PUCT MCTS, PPO/AlphaZero self-play
│   └── render/        # Unicode renderer + Matplotlib export
└── tests/
    ├── test_movement_jumps.py
    ├── test_wall_rules.py
    ├── test_canonical.py
    ├── test_accelerated_consistency.py
    ├── test_envs.py
    └── benchmark_sps.py
```

## License

GNU General Public License v3.0 or later. See [LICENSE](LICENSE).
