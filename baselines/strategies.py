"""Baseline pricing strategies — non-RL benchmarks to beat.

Each strategy is a callable: strategy(env) -> action (int).
"""

import numpy as np
from scipy.stats import poisson


def expected_min_sales(lams: np.ndarray, stock: int) -> np.ndarray:
    """E[min(Poisson(λ), S)] for an array of Poisson means λ and capacity S.

    Uses the identity E[min(X, S)] = Σ_{j=0}^{S-1} P(X > j) = Σ_{j=0}^{S-1}
    poisson.sf(j, λ). Captures the Poisson upside: selling out by chance yields
    more expected revenue than the deterministic min(E[X], S) would suggest.
    """
    if stock <= 0:
        return np.zeros_like(lams, dtype=float)
    j = np.arange(stock)[:, None]      # (S, 1)
    lam = np.asarray(lams, dtype=float)[None, :]  # (1, A)
    return poisson.sf(j, lam).sum(axis=0)         # (A,)


def fixed_price(action_idx: int = 2):
    """Always pick the same price level. Default: base price (action 2)."""
    def _strategy(env):
        return action_idx
    return _strategy


def random_price(seed: int | None = None):
    """Random price each day."""
    rng = np.random.default_rng(seed)

    def _strategy(env):
        return rng.integers(0, env.action_space.n)
    return _strategy


def rule_based(env) -> int:
    """Heuristic: discount when overstocked, raise price when stock is tight.

    Compares current stock-per-remaining-day to expected daily demand at
    base price. If stock is piling up → cut price. If stock is scarce → raise.

    Reads `env.base_demand` (the current regime in randomized mode) as an oracle.
    Kept for backward compatibility / as a weak reference baseline.
    """
    stock = env.current_stock
    days_left = env.total_days - env.current_day

    if days_left <= 0 or stock <= 0:
        return 0

    stock_per_day = stock / days_left
    expected_base = env.base_demand

    if stock_per_day > expected_base * 2.0:
        return 0  # deep discount — way too much stock
    elif stock_per_day > expected_base * 1.3:
        return 1  # light discount
    elif stock_per_day > expected_base * 0.7:
        return 2  # base price — about right
    elif stock_per_day > expected_base * 0.3:
        return 3  # light markup
    else:
        return 4  # heavy markup — stock almost gone


def adaptive_rule_based():
    """Stronger rule-based heuristic — "geride kalınca indir, öndeysen tut".

    Forward-looking: at each decision, estimate the latent regime from the
    history of observed (action, demand) pairs, then for every candidate price
    project the remaining-horizon profit (revenue − leftover penalty − holding
    cost) under that constant price, and pick the argmax. This is a one-step
    greedy receding-horizon controller — adapts to the regime WITHOUT oracle
    access to base_demand (it only uses observations the agent also has).

    Returns a strategy factory (stateful across steps within an episode,
    auto-reset on a new episode).
    """
    history = {"actions": [], "demands": []}

    def _strategy(env) -> int:
        days_left = env.total_days - env.current_day

        # Detect a fresh episode (day 0 means no step taken yet).
        if env.current_day == 0:
            history["actions"] = []
            history["demands"] = []
        else:
            # env.last_demand is the demand resulting from our most recent action
            # — record it for regime estimation (avoid double-record on retries).
            if len(history["demands"]) < env.current_day:
                history["demands"].append(env.last_demand)

        # Regime estimate from observed demands.
        # regime_i = demand_i / (base_price / price_i) ** elasticity
        if history["demands"]:
            regime_ests = []
            for a, d in zip(history["actions"], history["demands"]):
                p = env._prices[a]
                regime_ests.append(d / (env.base_price / p) ** env.demand_elasticity)
            regime_est = float(np.mean(regime_ests))
        else:
            # No observations yet: use midpoint of the regime range (or
            # base_demand in stationary mode) as an uninformed prior.
            if getattr(env, "randomize_regime", False):
                regime_est = 0.5 * (env.demand_low + env.demand_high)
            else:
                regime_est = env.base_demand

        if days_left <= 0 or env.current_stock <= 0:
            return 0

        # Expected daily demand at each price level under the estimated regime.
        expected_demands = np.array([
            regime_est * (env.base_price / p) ** env.demand_elasticity
            for p in env._prices
        ])

        # Project the rest of the horizon under a CONSTANT action each. Total
        # demand ~ Poisson(expected_daily * days_left). Use Poisson expectation
        # of min(demand, stock) — captures the "sell out by chance" upside that
        # the deterministic min(E[X], S) projection misses.
        lam = expected_demands * days_left
        projected_sales = expected_min_sales(lam, env.current_stock)
        projected_revenue = projected_sales * env._prices

        leftover = env.current_stock - projected_sales
        leftover_penalty = env.leftover_penalty_per_unit * leftover

        # Average stock held over remaining horizon ≈ current − half of sales.
        avg_stock_held = np.maximum(env.current_stock - projected_sales / 2.0, 0.0)
        holding = env.holding_cost_per_unit * avg_stock_held * days_left

        score = projected_revenue - leftover_penalty - holding
        best = int(np.argmax(score))

        history["actions"].append(best)
        return best

    return _strategy
