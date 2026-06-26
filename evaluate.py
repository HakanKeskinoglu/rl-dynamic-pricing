"""Evaluate the trained PPO agent against baselines.

Two modes, both run on the v2 regime-randomized environment:

  1) Multi-episode PAIRED comparison (default) — every policy runs on the SAME
     episode seed set (identical regime draws), so inter-episode regime variance
     cancels in the per-episode difference and SE(diff) shrinks. This is the
     honest statistic reported in the README. Success: mean(diff) > 2·SE(diff).

  2) Single-episode trajectory chart (--chart) — one representative episode
     comparing PPO vs each baseline on daily price / stock / cumulative profit.
     Saves portfolio_performance_chart.png.

Usage:
    python evaluate.py            # paired 500-episode comparison
    python evaluate.py --chart    # single-episode trajectory chart
    python evaluate.py --episodes 1000
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.pricing_env import DynamicPricingEnv, DEFAULT_ENV_CONFIG
from baselines.strategies import fixed_price, rule_based, adaptive_rule_based


# ---------------------------------------------------------------------------
# Episode runners — all see the SAME regime for a given seed (via reset(seed=s))
# ---------------------------------------------------------------------------

def run_episode(strategy, config, seed):
    """Run one episode for a non-RL (callable) strategy; return profit + trajectory."""
    env = DynamicPricingEnv(**config)
    env.reset(seed=seed)
    profit = 0.0
    prices, stocks, cum_rewards = [], [], []
    done = False
    while not done:
        action = strategy(env)
        price = env.base_price * env.price_levels[action]
        _, reward, terminated, truncated, _ = env.step(action)
        profit += reward
        done = terminated or truncated
        prices.append(price)
        stocks.append(env.current_stock)
        cum_rewards.append(profit)
    return profit, np.array(prices), np.array(stocks), np.array(cum_rewards)


def run_episode_rl(model, vec_norm, config, seed):
    """Run one PPO episode (deterministic policy) on the same regime/seed."""
    env = DynamicPricingEnv(**config)
    env.reset(seed=seed)
    profit = 0.0
    prices, stocks, cum_rewards = [], [], []
    done = False
    obs = env._obs()
    while not done:
        obs_norm = vec_norm.normalize_obs(obs)
        action, _ = model.predict(obs_norm, deterministic=True)
        action = int(action)
        price = env.base_price * env.price_levels[action]
        obs, reward, terminated, truncated, _ = env.step(action)
        profit += reward
        done = terminated or truncated
        prices.append(price)
        stocks.append(env.current_stock)
        cum_rewards.append(profit)
    return profit, np.array(prices), np.array(stocks), np.array(cum_rewards)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def paired_stats(diff):
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    t = mean / se if se > 0 else float("inf")
    return mean, se, t


# ---------------------------------------------------------------------------
# Mode 1: paired multi-episode comparison (README numbers)
# ---------------------------------------------------------------------------

def run_paired(model, vec_norm, config, episodes, chart=False):
    # Disjoint seeds from training for honesty.
    seeds = 1000 + np.arange(episodes)

    ppo = np.zeros(episodes)
    strategies = {
        "Best fixed (150 TL)": fixed_price(4),
        "Rule-based (oracle)": rule_based,
        "Rule-based (adaptive)": adaptive_rule_based(),
    }
    baseline = {name: np.zeros(episodes) for name in strategies}

    for i, s in enumerate(seeds):
        ppo[i], *_ = run_episode_rl(model, vec_norm, config, int(s))
        for name, strat in strategies.items():
            baseline[name][i], *_ = run_episode(strat, config, int(s))

    print("=" * 78)
    print(f"PAIRED EVALUATION — {episodes} episodes on identical regime draws")
    print("=" * 78)
    print(f"{'Policy':<26} {'Mean':>10} {'Std':>10}")
    print("-" * 48)
    print(f"{'PPO (RL agent)':<26} {np.mean(ppo):>10.1f} {np.std(ppo):>10.1f}")
    for name, arr in baseline.items():
        print(f"{name:<26} {np.mean(arr):>10.1f} {np.std(arr):>10.1f}")

    print()
    print("Paired per-episode differences (regime cancels):")
    print("-" * 78)
    print(f"{'Comparison':<40} {'mean(diff)':>10} {'SE(diff)':>10} {'t':>8} {'verdict':>8}")
    print("-" * 78)
    for name, arr in baseline.items():
        diff = ppo - arr
        mean, se, t = paired_stats(diff)
        verdict = "STRONG" if mean > 3 * se else ("PASS" if mean > 2 * se else ("weak" if mean > 0 else "FAIL"))
        print(f"{f'PPO - {name}':<40} {mean:>10.2f} {se:>10.2f} {t:>8.2f} {verdict:>8}")

    best_fixed = baseline["Best fixed (150 TL)"]
    df_mean, df_se, _ = paired_stats(ppo - best_fixed)
    print("-" * 78)
    pct = 100.0 * df_mean / np.mean(best_fixed)
    if df_mean > 3 * df_se:
        print(f"STRONG: PPO beats best fixed by +{df_mean:.1f} ({pct:+.1f}%) > 3·SE")
    elif df_mean > 2 * df_se:
        print(f"PASS:   PPO beats best fixed by +{df_mean:.1f} ({pct:+.1f}%) > 2·SE")
    else:
        print(f"FAIL:   PPO does not beat best fixed by 2·SE ({df_mean:+.1f})")
    print("=" * 78)

    if chart:
        plot_trajectories(model, vec_norm, config, seed=int(seeds[0]))


# ---------------------------------------------------------------------------
# Mode 2: single-episode trajectory chart
# ---------------------------------------------------------------------------

def plot_trajectories(model, vec_norm, config, seed=42):
    outcomes = {"PPO (RL)": run_episode_rl(model, vec_norm, config, seed)}
    for label, fn in [
        ("Fixed (150 TL)", fixed_price(4)),
        ("Fixed (100 TL)", fixed_price(2)),
        ("Rule-based (adaptive)", adaptive_rule_based()),
    ]:
        outcomes[label] = run_episode(fn, config, seed)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    days = np.arange(1, config["total_days"] + 1)
    cmap = plt.cm.tab10

    for idx, (label, (_, prices, stocks, rewards)) in enumerate(outcomes.items()):
        color = cmap(idx)
        d = min(len(prices), len(days))
        axes[0, 0].plot(days[:d], prices[:d], label=label, color=color, linewidth=2)
        axes[0, 1].plot(days[:d], stocks[:d], label=label, color=color, linewidth=2)
        axes[1, 0].plot(days[:d], rewards[:d], label=label, color=color, linewidth=2)

    for ax, title, ylabel in [
        (axes[0, 0], "Daily Price Decisions", "Price (TL)"),
        (axes[0, 1], "Stock Depletion", "Units Remaining"),
        (axes[1, 0], "Cumulative Profit", "Profit (TL)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("Day")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    axes[1, 1].axis("off")
    lines = ["SUMMARY (single episode)", ""]
    for label, (profit, _, _, _) in outcomes.items():
        lines.append(f"{label}: {profit:.0f} TL")
    axes[1, 1].text(0.1, 0.9, "\n".join(lines), fontfamily="monospace",
                    fontsize=10, va="top", transform=axes[1, 1].transAxes)

    fig.suptitle("RL vs Baselines — Single-Episode Trajectory (v2 randomized regime)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("portfolio_performance_chart.png", dpi=150)
    plt.close()
    print(f"\nSaved: portfolio_performance_chart.png (seed={seed})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chart", action="store_true",
                        help="Only produce the single-episode trajectory chart")
    parser.add_argument("--episodes", type=int, default=500,
                        help="Number of episodes for paired comparison")
    args = parser.parse_args()

    config = DEFAULT_ENV_CONFIG
    vec_env = DummyVecEnv([lambda: DynamicPricingEnv(**config)])
    vec_env = VecNormalize.load("models/vec_normalize.pkl", vec_env)
    vec_env.training = False
    model = PPO.load("models/ppo_pricing", env=vec_env)

    if args.chart:
        plot_trajectories(model, vec_env, config, seed=42)
    else:
        run_paired(model, vec_env, config, args.episodes, chart=False)


if __name__ == "__main__":
    main()