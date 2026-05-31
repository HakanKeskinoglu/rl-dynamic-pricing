# rl-dynamic-pricing

A reinforcement learning agent that learns a **dynamic pricing strategy** in a
simulated retail environment. Over a fixed selling season, the agent adjusts a
product's daily price to balance immediate revenue against holding costs and the
penalty of leftover stock at the end of the season.

> **Scope note.** This is a learning / portfolio project. The market is a
> **simplified simulation**, not a demand model fitted to real data. See
> [Limitations](#limitations). The point is the RL formulation and engineering,
> not a deployable pricing system.

---

## Problem

The task is modelled as a Markov Decision Process (MDP):

| Component | Definition |
|-----------|------------|
| **State** | `[normalized remaining days, normalized stock, recent demand signal]` |
| **Action** | A small set of discrete price levels (e.g. discount / base / markup) |
| **Reward** | `revenue − holding_cost − end_of_season_leftover_penalty` |

The core tension the agent has to resolve: discount too aggressively and you
liquidate stock but sacrifice margin; price too high and you keep more margin
per unit but carry stock you can't sell before the season ends.

---

## Why this repo exists

To practice four things end to end:

1. Framing a business problem as an MDP (state / action / reward design).
2. Building a custom [Gymnasium](https://gymnasium.farama.org/) environment that
   follows the standard API.
3. Training and evaluating an RL agent with
   [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
4. Checking **honestly** whether RL actually beats simple non-RL baselines —
   because "we used RL" is not a result on its own.

---

## Features

- **Custom Gymnasium environment** — `envs/pricing_env.py`
- **PPO agent** via Stable-Baselines3 (`MlpPolicy`, vector flat observations)
- **Baseline strategies** — fixed price, random, and a rule-based heuristic, so
  the RL agent's value can be measured against a real bar
- **Unit tests** for the environment (`tests/`) — episode length, termination,
  reward/penalty correctness
- **Evaluation + visualization** — pricing decisions, stock depletion, and
  cumulative profit over a season

---

## Results

*Measured over 500 episodes on the same configuration (30 days, 50 max stock,
base price 100 TL, 5 price levels, demand elasticity 1.5).*

| Strategy | Mean Profit (TL) | Std |
|---|---|---|
| **PPO (RL)** | **7,007** | 511 |
| Fixed (heavy markup, 150 TL) | 6,901 | 700 |
| Rule-based | 6,381 | 139 |
| Fixed (base price, 100 TL) | 4,960 | 7 |
| Random | 3,952 | 498 |
| Fixed (deep discount, 50 TL) | 2,488 | 3 |

The PPO agent earns **1.5% more** than the best non-RL baseline, with **27% lower
variance** (std 511 vs 700). The performance chart below shows a representative
single-episode trajectory:

![Performance chart](portfolio_performance_chart.png)

---

## Project structure

```
rl-dynamic-pricing/
├── envs/
│   └── pricing_env.py        # Custom Gymnasium environment
├── baselines/
│   └── strategies.py         # Fixed / random / rule-based policies
├── tests/
│   └── test_env.py           # Environment unit tests
├── train.py                  # Train the PPO agent
├── evaluate.py               # Evaluate + plot RL vs. baselines
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
gymnasium
stable-baselines3
numpy
matplotlib
seaborn
pytest
```

---

## Usage

```bash
# Run the environment tests first — they should pass before you train anything
pytest

# Train the PPO agent
python train.py

# Evaluate the trained agent against the baselines and produce the chart
python evaluate.py
```

---

## Limitations

This environment is intentionally simple. What it does **not** model:

- **Single product.** No cross-product or substitution effects.
- **No competition.** Competitor prices don't exist in the state.
- **Parametric demand.** Demand is a simple price-elasticity curve with Poisson
  noise, not fitted to any real dataset.
- **Discrete actions.** The agent picks from a handful of price levels, not a
  continuous price.
- **No transfer.** Results are specific to this simulation's parameters and say
  nothing about real markets.

It is a portfolio and learning project, not production software, and it is
described as such on purpose.

---

## License

MIT