"""Phase 2: Run baseline strategies and produce a profit comparison table.

Usage: python baselines/run_baselines.py
"""

import numpy as np
from envs.pricing_env import DynamicPricingEnv
from baselines.strategies import fixed_price, random_price, rule_based


def evaluate_strategy(strategy, env_config: dict, episodes: int = 1000) -> dict:
    """Run a strategy for N episodes and return profit statistics."""
    profits = np.zeros(episodes)

    for ep in range(episodes):
        env = DynamicPricingEnv(**env_config)
        env.reset()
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
    env_config = {
        "total_days": 30,
        "max_stock": 50,
        "base_price": 100.0,
        "price_levels": [0.5, 0.75, 1.0, 1.25, 1.5],
        "base_demand": 3.0,
        "demand_elasticity": 1.5,
        "holding_cost_per_unit": 0.1,
        "leftover_penalty_per_unit": 20.0,
    }

    strategies = {
        "Fixed (base price)": fixed_price(2),
        "Fixed (deep discount)": fixed_price(0),
        "Fixed (heavy markup)": fixed_price(4),
        "Random": random_price(seed=42),
        "Rule-based": rule_based,
    }

    print("=" * 70)
    print("BASELINE PROFIT COMPARISON")
    print("=" * 70)
    print(f"Environment: {env_config['total_days']} days, "
          f"{env_config['max_stock']} max stock, "
          f"{len(env_config['price_levels'])} price levels")
    print(f"Episodes per strategy: 1000\n")

    header = f"{'Strategy':<24} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'Median':>10}"
    print(header)
    print("-" * 74)

    results = {}
    for name, strategy in strategies.items():
        stats = evaluate_strategy(strategy, env_config, episodes=1000)
        results[name] = stats
        print(
            f"{name:<24} {stats['mean']:>10.1f} {stats['std']:>10.1f} "
            f"{stats['min']:>10.1f} {stats['max']:>10.1f} {stats['median']:>10.1f}"
        )

    print()
    best_baseline = max(results, key=lambda k: results[k]["mean"])
    print(f"Best baseline: {best_baseline} "
          f"({results[best_baseline]['mean']:.1f} mean profit)")
    print()
    print("This is the bar the RL agent must beat.")
    print("=" * 70)


if __name__ == "__main__":
    main()
