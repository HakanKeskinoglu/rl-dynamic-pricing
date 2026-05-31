"""
Phase 0: Tabular Q-learning on FrozenLake-v1
- Deterministic map (is_slippery=False)
- epsilon-greedy with decay
- Bellman update
- Learning curve plot
- Then slippery=True to see the stochastic challenge
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque


def train_qlearning(
    env,
    episodes=2000,
    lr=0.1,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.001,
    eval_every=100,
    eval_episodes=20,
):
    q = np.zeros((env.observation_space.n, env.action_space.n))
    epsilon = epsilon_start
    rewards = []
    eval_rewards = []

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q[state])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Bellman update
            best_next = np.max(q[next_state])
            q[state, action] += lr * (reward + gamma * best_next - q[state, action])

            state = next_state
            total_reward += reward

        rewards.append(total_reward)

        # Decay epsilon
        epsilon = max(epsilon_end, epsilon_start * np.exp(-epsilon_decay * ep))

        # Periodic evaluation (no exploration)
        if (ep + 1) % eval_every == 0:
            eval_total = 0
            for _ in range(eval_episodes):
                s, _ = env.reset()
                d = False
                ep_reward = 0
                while not d:
                    a = np.argmax(q[s])
                    s, r, term, trunc, _ = env.step(a)
                    d = term or trunc
                    ep_reward += r
                eval_total += ep_reward
            eval_rewards.append(eval_total / eval_episodes)

    return q, rewards, eval_rewards


def plot_learning_curve(rewards, title, window=100):
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    plt.figure(figsize=(10, 5))
    plt.plot(smoothed)
    plt.xlabel("Episode")
    plt.ylabel(f"Avg Reward ({window}-episode window)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    return plt


def print_policy(env, q):
    arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
    action_meaning = {0: "LEFT", 1: "DOWN", 2: "RIGHT", 3: "UP"}
    nrows, ncols = env.unwrapped.desc.shape
    print("Learned policy:")
    for r in range(nrows):
        row = ""
        for c in range(ncols):
            s = r * ncols + c
            tile = env.unwrapped.desc[r, c]
            if tile in [b"H", b"G"]:
                row += f"[{tile.decode():^5}]"
            else:
                best_a = np.argmax(q[s])
                row += f" {arrows[best_a]:^3} "
        print(row)
    print("\nQ-values (state → actions):")
    for s in range(env.observation_space.n):
        q_vals = ", ".join(
            [f"{action_meaning[a]}={q[s][a]:.3f}" for a in range(env.action_space.n)]
        )
        print(f"  S{s:2d}: {q_vals}")


# ============================================================
# Part 1: Deterministic FrozenLake
# ============================================================
print("=" * 60)
print("PART 1: Deterministic FrozenLake (is_slippery=False)")
print("=" * 60)

env_det = gym.make("FrozenLake-v1", is_slippery=False)

q_det, rewards_det, eval_det = train_qlearning(
    env_det,
    episodes=2000,
    lr=0.1,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.002,
)

print(f"\nFinal evaluation success rate: {eval_det[-1]:.2%}")
print_policy(env_det, q_det)

plot_learning_curve(rewards_det, "Deterministic FrozenLake — Q-Learning")
plt.savefig("scratch/learning_curve_deterministic.png", dpi=150)
plt.close()
print("\n[Saved: scratch/learning_curve_deterministic.png]")

# ============================================================
# Part 2: Stochastic FrozenLake (slippery)
# ============================================================
print("\n" + "=" * 60)
print("PART 2: Stochastic FrozenLake (is_slippery=True)")
print("=" * 60)
print("Without adjustments — high LR in stochastic env causes instability.")

env_stoch_naive = gym.make("FrozenLake-v1", is_slippery=True)

q_stoch_naive, rewards_naive, eval_naive = train_qlearning(
    env_stoch_naive,
    episodes=5000,
    lr=0.9,  # very high LR: Q-values will oscillate wildly in stochastic env
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.002,
)

print(f"\nNaive (high LR) success rate: {eval_naive[-1]:.2%}")

# Now with adjusted hyperparams
print("\n--- Adjusted: lower LR, more episodes, slower epsilon decay ---")

env_stoch_adj = gym.make("FrozenLake-v1", is_slippery=True)

q_stoch_adj, rewards_adj, eval_adj = train_qlearning(
    env_stoch_adj,
    episodes=20000,
    lr=0.1,   # moderate LR — smooths out stochastic noise
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.0002,
)

print(f"\nAdjusted success rate: {eval_adj[-1]:.2%}")
print_policy(env_stoch_adj, q_stoch_adj)

# Combined plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(
    np.convolve(rewards_naive, np.ones(100) / 100, mode="valid"),
    label="Naive (lr=0.9, 5k eps)",
)
plt.plot(
    np.convolve(rewards_adj, np.ones(100) / 100, mode="valid"),
    label="Adjusted (lr=0.1, 20k eps)",
)
plt.xlabel("Episode")
plt.ylabel("Avg Reward (100-ep window)")
plt.title("Stochastic FrozenLake — Naive vs Adjusted")
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
x_naive = range(100, 5000 + 1, 100)
x_adj = range(100, 20000 + 1, 100)
plt.plot(x_naive, eval_naive, label="Naive")
plt.plot(x_adj, eval_adj, label="Adjusted")
plt.xlabel("Episode")
plt.ylabel("Eval Success Rate")
plt.title("Evaluation over Training")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("scratch/learning_curve_stochastic.png", dpi=150)
plt.close()
print("\n[Saved: scratch/learning_curve_stochastic.png]")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Deterministic — final eval success: {eval_det[-1]:.2%}")
print(f"Stochastic naive — final eval success: {eval_naive[-1]:.2%}")
print(f"Stochastic adjusted — final eval success: {eval_adj[-1]:.2%}")
print(
    "\nKey insight: In stochastic environments, high learning rates cause Q-values to"
)
print(
    "oscillate because each experience is noisy. Lowering lr and training longer"
)
print(
    "lets the agent average out the noise and converge to the true expected values."
)
print("\nBellman update: Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)]")
print(
    "It nudges the current estimate toward the observed reward + discounted best future value."
)
