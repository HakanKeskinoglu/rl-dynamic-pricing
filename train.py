"""Phase 3: Train a PPO agent on DynamicPricingEnv and beat the baselines.

Usage:
    python train.py              # full training (500k steps)
    python train.py --quick      # fast sanity check (50k steps)
    python train.py --timesteps 200000
"""

import argparse
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.monitor import Monitor

from envs.pricing_env import DynamicPricingEnv


BEST_BASELINE = 6802.4  # fixed heavy-markup strategy


def make_env(config, seed=None):
    def _init():
        env = DynamicPricingEnv(**config)
        if seed is not None:
            env.reset(seed=seed)
        env = Monitor(env)
        return env
    return _init


def evaluate(model, vec_norm_env, config, episodes=100):
    """Deterministic evaluation using raw env, normalizing obs through vec_norm."""
    rewards = np.zeros(episodes)
    for ep in range(episodes):
        env = DynamicPricingEnv(**config)
        obs, _ = env.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            obs_norm = vec_norm_env.normalize_obs(obs)
            action, _ = model.predict(obs_norm, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            rewards[ep] += reward
    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards)),
        "min": float(np.min(rewards)),
        "max": float(np.max(rewards)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Quick sanity check (50k steps)")
    parser.add_argument("--timesteps", type=int, default=500_000, help="Total training timesteps")
    args = parser.parse_args()

    total_timesteps = 50_000 if args.quick else args.timesteps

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

    vec_env = DummyVecEnv([make_env(env_config, seed=42)])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, gamma=0.99)

    eval_env = DummyVecEnv([make_env(env_config, seed=123)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, gamma=0.99,
                            training=False)

    stop_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=8, min_evals=10, verbose=1
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="models/",
        log_path="logs/",
        eval_freq=25_000,
        n_eval_episodes=50,
        deterministic=True,
        callback_after_eval=stop_callback,
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="logs/tensorboard/",
        seed=42,
    )

    print(f"\nTraining PPO for {total_timesteps} timesteps...")
    print(f"Best baseline to beat: {BEST_BASELINE:.1f}\n")

    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    model.save("models/ppo_pricing")
    vec_env.save("models/vec_normalize.pkl")
    print(f"\nModel saved to models/ppo_pricing.zip")

    print("\n--- Final deterministic evaluation (100 episodes) ---")
    stats = evaluate(model, vec_env, env_config, episodes=100)
    print(f"  Mean: {stats['mean']:.1f}  Std: {stats['std']:.1f}")
    print(f"  Min:  {stats['min']:.1f}  Max: {stats['max']:.1f}")

    delta = stats["mean"] - BEST_BASELINE
    if delta > 0:
        print(f"\n*** RL beats best baseline by +{delta:.1f}  ✓ ***")
    else:
        print(f"\n*** RL below baseline by {delta:.1f} — needs more tuning ***")


if __name__ == "__main__":
    main()
