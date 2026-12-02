"""Throughput and action-mask latency profiler.

Run with ``python -m tests.benchmark_sps`` or ``blocade-benchmark``.

The benchmark measures:

* uncached legal-action-mask latency,
* raw engine transitions (mask + state update, no observation),
* full training steps (mask + state + canonical observation),
* complete random-game rollouts.

The Numba backend is warmed up before timing so compilation is excluded.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from blocade_rl import BlocadeEngine
from blocade_rl.core.accelerated import NUMBA_AVAILABLE


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def make_engine(use_numba: bool, max_ply: int = 200) -> BlocadeEngine:
    return BlocadeEngine(max_ply=max_ply, use_numba=use_numba)


def warm_up(use_numba: bool) -> None:
    if not use_numba:
        return
    engine = make_engine(True)
    engine.observation()
    engine.legal_actions()


def benchmark_masks(use_numba: bool, samples: int, rng: np.random.Generator, max_ply: int) -> dict:
    """Time uncached ``legal_actions`` calls on rolling random states."""
    engine = make_engine(use_numba, max_ply)
    latencies: list[float] = []
    for i in range(samples):
        if engine.state.done:
            engine.reset()
        if i % 5 == 0:
            # Keep the position non-trivial (avoid a depleted-wall board).
            engine.state.walls_left[:] = 10
            engine._mask_valid = False
            engine._canonical_valid = False
        engine._mask_valid = False
        engine._canonical_valid = False
        t0 = time.perf_counter()
        mask = engine.legal_actions()
        latencies.append((time.perf_counter() - t0) * 1e6)
        legal = np.flatnonzero(mask[:12])
        if legal.size == 0:
            engine.reset()
            continue
        engine.apply(int(rng.choice(legal)))
    return {
        "samples": len(latencies),
        "mean_us": statistics.fmean(latencies),
        "median_us": statistics.median(latencies),
        "p95_us": _percentile(latencies, 0.95),
        "max_us": max(latencies),
    }


def benchmark_transitions(
    use_numba: bool, games: int, max_ply: int, rng: np.random.Generator
) -> dict:
    """Full games with mask + state update, no observation tensor."""
    engine = make_engine(use_numba, max_ply)
    total = 0
    decisive = 0
    draws = 0
    t0 = time.perf_counter()
    for _ in range(games):
        engine.reset()
        while not engine.state.done:
            mask = engine.canonical_action_mask()
            action = int(rng.choice(np.flatnonzero(mask)))
            engine.apply_canonical(action)
            total += 1
        decisive += engine.state.winner >= 0
        draws += engine.state.winner < 0
    elapsed = time.perf_counter() - t0
    return {
        "plies": total,
        "seconds": elapsed,
        "steps_per_second": total / elapsed,
        "games_per_second": games / elapsed,
        "avg_game_length": total / max(1, games),
        "decisive": decisive,
        "draws": draws,
    }


def benchmark_full_steps(
    use_numba: bool, games: int, max_ply: int, rng: np.random.Generator
) -> dict:
    """Training-style steps including observation construction."""
    engine = make_engine(use_numba, max_ply)
    total = 0
    t0 = time.perf_counter()
    for _ in range(games):
        engine.reset()
        while not engine.state.done:
            mask = engine.canonical_action_mask()
            action = int(rng.choice(np.flatnonzero(mask)))
            engine.step_canonical(action)
            total += 1
    elapsed = time.perf_counter() - t0
    return {
        "plies": total,
        "seconds": elapsed,
        "steps_per_second": total / elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--mask-samples", type=int, default=2000)
    parser.add_argument("--max-ply", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-numba", action="store_true", help="force the pure-Python engine")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    use_numba = bool(NUMBA_AVAILABLE and not args.no_numba)
    warm_up(use_numba)
    rng = np.random.default_rng(args.seed)

    mask_stats = benchmark_masks(use_numba, args.mask_samples, rng, args.max_ply)
    raw = benchmark_transitions(use_numba, args.games, args.max_ply, rng)
    full = benchmark_full_steps(use_numba, max(1, args.games // 2), args.max_ply, rng)
    result = {
        "backend": "numba" if use_numba else "python",
        "max_ply": args.max_ply,
        "mask": mask_stats,
        "transitions": raw,
        "full_step": full,
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Blocade-RL throughput benchmark (backend={result['backend']})")
        print("=" * 62)
        print(
            f"Action mask (uncached)  : mean {mask_stats['mean_us']:.1f} us | "
            f"median {mask_stats['median_us']:.1f} us | p95 {mask_stats['p95_us']:.1f} us"
        )
        print(
            f"Engine transitions      : {raw['steps_per_second']:,.0f} plies/s | "
            f"{raw['games_per_second']:,.1f} games/s"
        )
        print(
            f"Full steps + observation: {full['steps_per_second']:,.0f} plies/s"
        )
        print(
            f"Avg random game length  : {raw['avg_game_length']:.1f} plies "
            f"({raw['decisive']} decisive, {raw['draws']} draws)"
        )
        print("=" * 62)
        if not use_numba:
            print("Numba unavailable/disabled: pure-Python fallback.")
        print("Vectorized >500k plies/s requires a batch/JAX or GPU engine,")
        print("which is outside this single-game CPU implementation.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
