"""Baseline pricing strategies — non-RL benchmarks to beat.

Each strategy is a callable: strategy(env) -> action (int).
"""

import numpy as np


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
