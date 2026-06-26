"""Run baseline strategies and produce a profit comparison table.

Includes a grid search over every fixed price level so that "best fixed" is
honest for the v2 randomized regime — no reusing v1's "heavy markup = best".

Usage: python baselines/run_baselines.py
"""

import numpy as np
from envs.pricing_env import DynamicPricingEnv, DEFAULT_ENV_CONFIG
from baselines.strategies import (
    fixed_price, random_price, rule_based, adaptive_rule_based,
)


def evaluate_strategy(strategy, env_config: dict, episodes: int = 1000) -> dict:
    """Run a strategy for N episodes and return profit statistics.

    The strategy receives a brand-new env each call so stateful factories
    (e.g. adaptive_rule_based) track per-episode history correctly.
    """
    profits = np.zeros(episodes)

    for ep in range(episodes):
        env = DynamicPricingEnv(**env_config)
        env.reset(seed=ep)
        terminated = truncated = False
        total_profit = 0.0

        while not (terminated or truncated):
            action = strategy(env)
            _, reward, terminated, truncated, _ = env.step(action)
            total_profit += reward

        profits[ep] = total_profit

    return {
        "mean": float(np.mean(profits)),
        "std": float(np.std(profits)),
        "min": float(np.min(profits)),
        "max": float(np.max(profits)),
        "median": float(np.median(profits)),
    }


def main():
    env_config = DEFAULT_ENV_CONFIG

    # Grid: one fixed-price strategy per price level — honest "best fixed".
    n_levels = len(env_config["price_levels"])
    fixed_strategies = {
        f"Fixed ({env_config['base_price'] * lvl:.0f} TL)": fixed_price(i)
        for i, lvl in enumerate(env_config["price_levels"])
    }
    strategies = {
        **fixed_strategies,
        "Random": random_price(seed=42),
        "Rule-based (oracle)": rule_based,
        "Rule-based (adaptive)": adaptive_rule_based(),
    }

    print("=" * 70)
    print("BASELINE PROFIT COMPARISON (v2 randomized regime)")
    print("=" * 70)
    print(f"Environment: {env_config['total_days']} days, "
          f"{env_config['max_stock']} max stock, "
          f"{n_levels} price levels, "
          f"demand ∈ [{env_config['demand_low']}, {env_config['demand_high']}]")
    print(f"Episodes per strategy: 1000\n")

    header = f"{'Strategy':<26} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'Median':>10}"
    print(header)
    print("-" * 78)

    results = {}
    for name, strategy in strategies.items():
        stats = evaluate_strategy(strategy, env_config, episodes=1000)
        results[name] = stats
        print(
            f"{name:<26} {stats['mean']:>10.1f} {stats['std']:>10.1f} "
            f"{stats['min']:>10.1f} {stats['max']:>10.1f} {stats['median']:>10.1f}"
        )

    print()
    fixed_names = list(fixed_strategies.keys())
    best_fixed_name = max(fixed_names, key=lambda k: results[k]["mean"])
    best_fixed_mean = results[best_fixed_name]["mean"]
    best_baseline_name = max(results, key=lambda k: results[k]["mean"])
    print(f"Best fixed price  : {best_fixed_name}  ({best_fixed_mean:.1f} mean)")
    print(f"Best overall       : {best_baseline_name} "
          f"({results[best_baseline_name]['mean']:.1f} mean)")
    print()
    print("PPO must beat the best FIXED (non-adaptive) bar to prove adaptation.")
    print("=" * 70)


if __name__ == "__main__":
    main()
