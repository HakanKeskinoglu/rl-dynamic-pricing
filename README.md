# rl-dynamic-pricing

A reinforcement learning agent that learns a **dynamic pricing strategy** in a
simulated retail environment. Over a fixed selling season, the agent adjusts a
product's daily price to balance immediate revenue against holding costs and the
penalty of leftover stock at the end of the season.

> **Scope note.** This is a learning / portfolio project. The market is a
> **simplified simulation**, not a demand model fitted to real data. See
> [Limitations](#limitations). The point is the RL formulation and engineering,
> not a deployable pricing system.

## The v1 → v2 story

**v1 was too easy.** The environment drew demand from a *fixed* `base_demand`
every episode, so the regime never changed. Under a stationary regime the
optimal policy really is just "set the best fixed price" — and RL could only
beat it by a noisy ~1.5%, which is not a meaningful win.

**v2 makes the regime random.** Each `reset()` now draws `base_demand` uniformly
from `[2.0, 4.0]` (a 2× range). A single fixed price can no longer be optimal
across all regimes: in low regimes a high price leaves stock on the shelf (you
eat the leftover penalty), in high regimes the same price clears the inventory
effortlessly (you leave margin on the table). Adaptation is now *mandatory* for
optimal performance.

Two silent correctness bugs were also fixed as part of v2 (both caught by tests
written before the code — see `tests/test_env.py`):

- **Regime cache staleness.** `_expected_demands` was computed once in `__init__`
  and never refreshed after `reset()` re-drew `base_demand`, so `step()` would
  sample Poisson noise from the *previous* regime while the agent observed the
  *new* one. Now recomputed every reset.
- **Regime-relative normalization.** The demand normalization scale used to be
  derived from the per-episode `base_demand`, which made the same absolute
  demand map to different normalized values across regimes — i.e. the agent could
  *not* infer the regime from its observation. The scale is now a single fixed
  constant (`demand_high × lowest-price factor`) computed once in `__init__`, so
  the absolute demand level — and hence the regime — stays observable.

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

- **Custom Gymnasium environment** — `envs/pricing_env.py` with regime
  randomization (`demand_low` / `demand_high` drawn fresh each `reset()`).
- **PPO agent** via Stable-Baselines3 (`MlpPolicy`, `VecNormalize` observations
  and rewards, `EvalCallback` with early stop).
- **Baseline strategies** — every fixed price level (grid search finds the
  honest "best fixed"), a rule-based heuristic with oracle regime access, and a
  stronger *observation-only* adaptive rule-based controller that estimates the
  regime from its own `(action, demand)` history.
- **Unit tests** for the environment (`tests/`) — episode length, termination,
  reward/penalty correctness, regime randomization, freshness of the demand
  cache, fixed vs regime-relative normalization, two-end calibration, and SB3
  `check_env` API conformance.
- **Paired evaluation + visualization** — `evaluate.py` runs every policy on
  the *same* episode seed set (identical regime draws) so inter-episode regime
  variance cancels in the per-episode difference and the standard error of that
  difference is small. Also produces a single-episode trajectory chart.

---

## Results

### v1 — stationary regime (fixed `base_demand = 3.0`)

*500 episodes.* The regime never changed, so the optimal policy was a fixed
price. RL only edged out the best fixed price by ~1.5% — within the noise.

| Strategy | Mean Profit (TL) | Std |
|---|---|---|
| **PPO (RL)** | **7,007** | 511 |
| Fixed (heavy markup, 150 TL) | 6,901 | 700 |
| Rule-based | 6,381 | 139 |
| Fixed (base price, 100 TL) | 4,960 | 7 |
| Random | 3,952 | 498 |
| Fixed (deep discount, 50 TL) | 2,488 | 3 |

### v2 — randomized regime (`base_demand ∈ [2.0, 4.0]` per episode)

*500 episodes, paired (identical regime draws for every policy).* Because the
optimal fixed price now varies with the regime, "best fixed" is no longer
optimal on average. PPO beats it by a clear, statistically significant margin
in the paired test (`mean(diff) > 2·SE(diff)` is the bar; here `> 3·SE`).

| Policy | Mean Profit (TL) | Std |
|---|---|---|
| **PPO (RL)** | **6,670** | 794 |
| Best fixed (150 TL) | 6,426 | 1,224 |
| Rule-based (adaptive) | 6,500 | 745 |
| Rule-based (oracle) | 6,238 | 483 |

Paired per-episode differences (regime variance cancels):

| Comparison | mean(diff) | SE(diff) | t | verdict |
|---|---|---|---|---|
| PPO − Best fixed (150 TL) | **+245** | 27 | **9.08** | **STRONG (>3·SE)** |
| PPO − Rule-based (adaptive) | +171 | 18 | 9.30 | STRONG |
| PPO − Rule-based (oracle) | +433 | 19 | 23.0 | STRONG |

**PPO beats the best fixed price by ~3.8% in the paired comparison**, with a
*t*-statistic of 9 — far above the `2·SE` success bar. In v1 the same env
returned a noisy ~1.5% because the regime never changed; making the regime
random is what turned a vacuous problem into a real one and let RL demonstrate
genuine adaptation. The single-episode trajectory chart below shows a
representative run:

![Performance chart](portfolio_performance_chart.png)

> Regime randomization is what creates the adaptation problem. The two silent
> env bugs (stale demand cache and regime-relative normalization) had to be
> fixed first — without them the agent would have been silently taught the
> wrong `step()` distribution and a regime-blind observation.

---

## Project structure

```
rl-dynamic-pricing/
├── envs/
│   └── pricing_env.py        # Custom Gymnasium environment (regime-randomized)
├── baselines/
│   ├── strategies.py         # Fixed / random / rule-based / adaptive policies
│   └── run_baselines.py       # Grid-search + baseline profit table
├── tests/
│   └── test_env.py           # Environment unit tests (v1 + v2)
├── train.py                  # Train the PPO agent
├── evaluate.py               # Paired evaluation + trajectory chart
├── requirements.txt
├── LICENSE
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
scipy
matplotlib
seaborn
pytest
```

---

## Usage

```bash
# Run the environment tests first — they should pass before you train anything
pytest

# Train the PPO agent (500k steps by default; --quick for a 50k sanity check)
python train.py

# Paired evaluation: every policy on the same regime draws (README numbers)
python evaluate.py

# Single-episode trajectory chart (saves portfolio_performance_chart.png)
python evaluate.py --chart
```

Training writes `models/ppo_pricing.zip` + `models/vec_normalize.pkl` and logs to
`logs/` (TensorBoard). Both are git-ignored (regenerate from `train.py`).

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