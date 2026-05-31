"""Phase 4: Evaluate trained RL agent vs baselines — side-by-side comparison.

Usage:
    python evaluate.py   # generates portfolio_performance_chart.png
"""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from envs.pricing_env import DynamicPricingEnv
from baselines.strategies import fixed_price, random_price, rule_based

SEED = 42
CMAP = plt.cm.tab10


def make_env(config, seed=None):
    def _init():
        env = DynamicPricingEnv(**config)
        if seed is not None:
            env.reset(seed=seed)
        return Monitor(env)
    return _init


def run_episode_rl(model, vec_norm, config, seed):
    """Run one episode with the RL agent, recording trajectory."""
    env = DynamicPricingEnv(**config)
    obs, _ = env.reset(seed=seed)
    done = False
    prices, stocks, rewards = [], [], []
    cum = 0
    while not done:
        obs_norm = vec_norm.normalize_obs(obs)
        action, _ = model.predict(obs_norm, deterministic=True)
        action = int(action)
        price = env.base_price * env.price_levels[action]
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        cum += reward
        prices.append(price)
        stocks.append(env.current_stock)
        rewards.append(cum)
    return np.array(prices), np.array(stocks), np.array(rewards)


def run_episode_baseline(strategy_fn, config, seed):
    """Run one episode with a baseline strategy."""
    env = DynamicPricingEnv(**config)
    env.reset(seed=seed)
    done = False
    prices, stocks, rewards = [], [], []
    cum = 0
    while not done:
        action = strategy_fn(env)
        price = env.base_price * env.price_levels[action]
        _, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        cum += reward
        prices.append(price)
        stocks.append(env.current_stock)
        rewards.append(cum)
    return np.array(prices), np.array(stocks), np.array(rewards)


def main():
    config = {
        "total_days": 30,
        "max_stock": 50,
        "base_price": 100.0,
        "price_levels": [0.5, 0.75, 1.0, 1.25, 1.5],
        "base_demand": 3.0,
        "demand_elasticity": 1.5,
        "holding_cost_per_unit": 0.1,
        "leftover_penalty_per_unit": 20.0,
    }

    vec_env = DummyVecEnv([make_env(config)])
    vec_env = VecNormalize.load("models/vec_normalize.pkl", vec_env)
    vec_env.training = False
    model = PPO.load("models/ppo_pricing", env=vec_env)

    outcomes = {}
    outcomes["PPO (RL)"] = run_episode_rl(model, vec_env, config, SEED)
    outcomes["Fixed (base)"] = run_episode_baseline(fixed_price(2), config, SEED)
    outcomes["Fixed (markup)"] = run_episode_baseline(fixed_price(4), config, SEED)
    outcomes["Fixed (discount)"] = run_episode_baseline(fixed_price(0), config, SEED)
    outcomes["Rule-based"] = run_episode_baseline(rule_based, config, SEED)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    days = np.arange(1, config["total_days"] + 1)

    for idx, (label, (prices, stocks, rewards)) in enumerate(outcomes.items()):
        color = CMAP(idx)
        d = min(len(prices), len(days))

        # Panel 1: Price
        axes[0, 0].plot(days[:d], prices[:d], label=label, color=color, linewidth=2)

        # Panel 2: Stock
        axes[0, 1].plot(days[:d], stocks[:d], label=label, color=color, linewidth=2)

        # Panel 3: Cumulative profit
        axes[1, 0].plot(days[:d], rewards[:d], label=label, color=color, linewidth=2)

    axes[0, 0].set_title("Daily Price Decisions")
    axes[0, 0].set_xlabel("Day")
    axes[0, 0].set_ylabel("Price (TL)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].set_title("Stock Depletion")
    axes[0, 1].set_xlabel("Day")
    axes[0, 1].set_ylabel("Units Remaining")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].set_title("Cumulative Profit")
    axes[1, 0].set_xlabel("Day")
    axes[1, 0].set_ylabel("Profit (TL)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].axis("off")
    summary_lines = [
        "SUMMARY (seed=42)",
        "",
    ]
    for label, (_, _, rewards) in outcomes.items():
        summary_lines.append(f"{label}: {rewards[-1]:.0f} TL")
    axes[1, 1].text(0.1, 0.9, "\n".join(summary_lines), fontfamily="monospace",
                    fontsize=10, va="top", transform=axes[1, 1].transAxes)

    fig.suptitle("RL vs Baselines — Single-Episode Trajectory Comparison",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("portfolio_performance_chart.png", dpi=150)
    plt.close()
    print("Saved: portfolio_performance_chart.png")
    print(f"\nFinal profits: { {k: f'{v[2][-1]:.0f}' for k, v in outcomes.items()} }")


if __name__ == "__main__":
    main()
