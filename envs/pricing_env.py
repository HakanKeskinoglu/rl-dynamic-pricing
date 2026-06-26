"""DynamicPricingEnv — single-product dynamic pricing as a Gymnasium MDP.

State:  [normalized_day, normalized_stock, normalized_last_demand]
Action: discrete price level index (maps to a price multiplier)
Reward: revenue − holding_cost − end_of_season_leftover_penalty
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class DynamicPricingEnv(gym.Env):
    def __init__(
        self,
        total_days: int = 30,
        max_stock: int = 50,
        base_price: float = 100.0,
        price_levels: list | None = None,
        base_demand: float = 3.0,
        demand_low: float | None = None,
        demand_high: float | None = None,
        demand_elasticity: float = 1.5,
        holding_cost_per_unit: float = 0.1,
        leftover_penalty_per_unit: float = 20.0,
        seed: int | None = None,
    ):
        super().__init__()

        self.total_days = total_days
        self.max_stock = max_stock
        self.base_price = base_price
        self.price_levels = (
            price_levels if price_levels is not None
            else [0.5, 0.75, 1.0, 1.25, 1.5]
        )
        self.demand_elasticity = demand_elasticity
        self.holding_cost_per_unit = holding_cost_per_unit
        self.leftover_penalty_per_unit = leftover_penalty_per_unit

        # Regime-randomization mode (v2): base_demand drawn per reset() from
        # [demand_low, demand_high]. If only base_demand is given, the env stays
        # stationary (v1 behavior, kept for backward compatibility).
        self.randomize_regime = demand_low is not None and demand_high is not None
        if self.randomize_regime:
            self.demand_low = float(demand_low)
            self.demand_high = float(demand_high)
            # placeholder until reset() draws the actual regime
            self.base_demand = float(demand_low)
        else:
            self.demand_low = None
            self.demand_high = None
            self.base_demand = float(base_demand)

        n_actions = len(self.price_levels)
        self.action_space = spaces.Discrete(n_actions)

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # _prices are independent of base_demand — compute once.
        self._prices = self.base_price * np.array(self.price_levels)

        # FIXED demand-normalization scale, computed once in __init__.
        # In randomized mode the scale uses the HIGHEST possible regime so the
        # absolute demand level (hence the regime) stays observable to the agent.
        # In fixed mode the scale is just _expected_demands[0] (v1 behavior).
        if self.randomize_regime:
            self.max_expected_demand = float(
                self.demand_high
                * (self.base_price / self._prices[0]) ** self.demand_elasticity
            )
        else:
            self._recompute_expected_demands()
            self.max_expected_demand = float(self._expected_demands[0])

        # Seed base-class RNG (used by gymnasium/SB3 check_env). super().reset
        # in reset() will re-seed self.np_random; seed here too so that an env
        # constructed with a seed and then reset() without one stays reproducible.
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        self.current_day = 0
        self.current_stock = 0
        self.last_demand = 0.0

    def _recompute_expected_demands(self) -> None:
        """Recompute _expected_demands from the CURRENT base_demand.

        Must be called after every change to base_demand (e.g. each reset() in
        randomized mode). _prices already set in __init__ (base_demand-independent)."""
        self._expected_demands = (
            self.base_demand * (self.base_price / self._prices) ** self.demand_elasticity
        )

    def reset(self, seed: int | None = None, options: dict | None = None):
        # Gymnasium standard: seeds self.np_random (base-class RNG).
        super().reset(seed=seed)

        if self.randomize_regime:
            # Draw this episode's regime. 🔪 _expected_demands MUST be refreshed
            # right after, otherwise step() would Poisson-sample from the stale
            # (previous) regime's mean.
            self.base_demand = float(
                self.np_random.uniform(self.demand_low, self.demand_high)
            )
        # max_expected_demand stays FIXED (set once in __init__) — regime must
        # remain readable from the observation. 🔪
        self._recompute_expected_demands()

        self.current_day = 0
        self.current_stock = self.max_stock
        self.last_demand = 0.0

        return self._obs(), {}

    def step(self, action: int):
        actual_price = self._prices[action]
        expected_demand = self._expected_demands[action]

        raw_demand = self.np_random.poisson(expected_demand)
        sales = min(raw_demand, self.current_stock)
        revenue = sales * actual_price

        self.current_stock -= sales
        self.current_day += 1
        self.last_demand = raw_demand

        holding_cost = self.holding_cost_per_unit * self.current_stock
        reward = revenue - holding_cost

        terminated = self.current_stock == 0

        if self.current_day >= self.total_days:
            reward -= self.leftover_penalty_per_unit * self.current_stock
            terminated = True

        return self._obs(), reward, terminated, False, {}

    def _obs(self) -> np.ndarray:
        day_norm = self.current_day / self.total_days
        stock_norm = self.current_stock / self.max_stock
        if self.max_expected_demand > 0:
            demand_norm = min(self.last_demand / self.max_expected_demand, 1.0)
        else:
            demand_norm = 0.0

        return np.array([day_norm, stock_norm, demand_norm], dtype=np.float32)


DEFAULT_ENV_CONFIG = {
    "total_days": 30,
    "max_stock": 50,
    "base_price": 100.0,
    "price_levels": [0.5, 0.75, 1.0, 1.25, 1.5],
    # v2: regime randomization — base_demand drawn per reset() from [low, high].
    "demand_low": 2.0,
    "demand_high": 4.0,
    "demand_elasticity": 1.5,
    "holding_cost_per_unit": 0.1,
    "leftover_penalty_per_unit": 20.0,
}
