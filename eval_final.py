"""Quick script to compute final comparison numbers for README."""

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from envs.pricing_env import DynamicPricingEnv
from baselines.strategies import fixed_price, random_price, rule_based


def make_env(config):
    def _init():
        env = DynamicPricingEnv(**config)
        return Monitor(env)
    return _init


def evaluate_strategy(strategy, config, episodes=200):
    profits = np.zeros(episodes)
    for ep in range(episodes):
        env = DynamicPricingEnv(**config)
        env.reset(seed=ep)
        done = False
        while not done:
            action = strategy(env)
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            profits[ep] += reward
    return float(np.mean(profits)), float(np.std(profits))


def evaluate_rl(model, vec_norm, config, episodes=200):
    profits = np.zeros(episodes)
    for ep in range(episodes):
        env = DynamicPricingEnv(**config)
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            obs_norm = vec_norm.normalize_obs(obs)
            action, _ = model.predict(obs_norm, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
            profits[ep] += reward
    return float(np.mean(profits)), float(np.std(profits))


config = {
    "total_days": 30, "max_stock": 50, "base_price": 100.0,
    "price_levels": [0.5, 0.75, 1.0, 1.25, 1.5],
    "base_demand": 3.0, "demand_elasticity": 1.5,
    "holding_cost_per_unit": 0.1, "leftover_penalty_per_unit": 20.0,
}

vec_env = DummyVecEnv([make_env(config)])
vec_env = VecNormalize.load("models/vec_normalize.pkl", vec_env)
vec_env.training = False
model = PPO.load("models/ppo_pricing", env=vec_env)

episodes = 500
print(f"Evaluating {episodes} episodes each...\n")

rl_mean, rl_std = evaluate_rl(model, vec_env, config, episodes)

results = {}
for name, strategy in [
    ("Fixed (base price, 100TL)", fixed_price(2)),
    ("Fixed (deep discount, 50TL)", fixed_price(0)),
    ("Fixed (heavy markup, 150TL)", fixed_price(4)),
    ("Random", random_price(seed=42)),
    ("Rule-based", rule_based),
]:
    mean, std = evaluate_strategy(strategy, config, episodes)
    results[name] = (mean, std)

print(f"{'Strategy':<32} {'Mean':>10} {'Std':>10}")
print("-" * 54)
for name, (mean, std) in sorted(results.items(), key=lambda x: -x[1][0]):
    print(f"{name:<32} {mean:>10.1f} {std:>10.1f}")
print(f"{'PPO (RL agent)':<32} {rl_mean:>10.1f} {rl_std:>10.1f}")

print(f"\nPPO beats best baseline by {rl_mean - max(v[0] for v in results.values()):.1f}")
