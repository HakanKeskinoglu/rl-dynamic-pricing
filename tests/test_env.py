"""Phase 1: Environment tests — write BEFORE the implementation (TDD)."""

import numpy as np
import pytest
from envs.pricing_env import DynamicPricingEnv


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env_default():
    return DynamicPricingEnv(seed=42)


@pytest.fixture
def env_small():
    """Small env for fast termination tests."""
    return DynamicPricingEnv(total_days=10, max_stock=20, seed=42)


# ---------------------------------------------------------------------------
# 1. reset() — initial state
# ---------------------------------------------------------------------------

class TestReset:
    def test_initial_state_values(self, env_default):
        obs, info = env_default.reset()
        expected = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        np.testing.assert_array_almost_equal(obs, expected, decimal=5,
            err_msg="Initial state should be [day=0, stock=1.0, last_demand=0.0]")

    def test_current_day_zero(self, env_default):
        env_default.reset()
        assert env_default.current_day == 0

    def test_current_stock_equals_max_stock(self, env_default):
        env_default.reset()
        assert env_default.current_stock == env_default.max_stock

    def test_observation_space_contains_initial_obs(self, env_default):
        obs, _ = env_default.reset()
        assert env_default.observation_space.contains(obs), \
            f"Initial obs {obs} outside observation_space"

    def test_info_returns_empty_dict(self, env_default):
        _, info = env_default.reset()
        assert info == {}


# ---------------------------------------------------------------------------
# 2. Day increment — catches double-increment bug
# ---------------------------------------------------------------------------

class TestDayIncrement:
    def test_after_one_step_day_is_one(self, env_default):
        env_default.reset()
        env_default.step(0)
        assert env_default.current_day == 1

    def test_after_n_steps_day_is_n(self, env_small):
        env_small.reset()
        for n in range(1, 6):
            _, _, terminated, truncated, _ = env_small.step(env_small.action_space.sample())
            if terminated or truncated:
                break
            assert env_small.current_day == n, \
                f"After {n} steps, current_day={env_small.current_day} (expected {n})"

    def test_day_never_exceeds_total_days(self, env_small):
        env_small.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env_small.step(0)
        assert env_small.current_day <= env_small.total_days


# ---------------------------------------------------------------------------
# 3. Termination conditions
# ---------------------------------------------------------------------------

class TestTermination:
    def test_terminated_when_stock_depleted(self):
        env = DynamicPricingEnv(total_days=30, max_stock=2, base_demand=20.0, seed=42)
        env.reset()
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated) and steps < 30:
            _, _, terminated, truncated, _ = env.step(0)  # lowest price
            steps += 1
        assert terminated, "Must terminate when stock reaches 0"
        assert env.current_stock == 0

    def test_terminated_at_last_day(self):
        env = DynamicPricingEnv(total_days=3, seed=42)
        env.reset()
        for _ in range(3):
            _, _, terminated, truncated, _ = env.step(1)
        assert terminated or truncated, "Episode must end on or before last day"

    def test_not_terminated_before_last_day_with_stock(self, env_default):
        env_default.reset()
        for _ in range(5):
            _, _, terminated, truncated, _ = env_default.step(env_default.action_space.sample())
            assert not (terminated or truncated), \
                f"Should not end at day {env_default.current_day} with stock {env_default.current_stock}"


# ---------------------------------------------------------------------------
# 4. End-of-period penalty
# ---------------------------------------------------------------------------

class TestEndOfPeriodPenalty:
    def test_leftover_penalty_applied_at_last_step(self):
        env = DynamicPricingEnv(
            total_days=3, max_stock=5,
            base_demand=0.0,           # no demand → all stock leftover
            leftover_penalty_per_unit=10.0,
            seed=42,
        )
        env.reset()
        reward_sum = 0.0
        for _ in range(3):
            _, reward, terminated, truncated, _ = env.step(2)  # any action
            reward_sum += reward

        # leftover penalty = 5 * 10 = -50, plus holding costs
        assert reward_sum <= -50.0, \
            f"Total reward {reward_sum} should include leftover penalty -50"

    def test_no_leftover_penalty_when_stock_zero(self):
        env = DynamicPricingEnv(
            total_days=10, max_stock=2,
            base_demand=50.0,           # huge demand → sell out fast
            leftover_penalty_per_unit=100.0,
            seed=42,
        )
        env.reset()
        reward_sum = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            _, reward, terminated, truncated, _ = env.step(0)
            reward_sum += reward
        # Sold out before end → no big leftover penalty
        assert reward_sum > -10.0, \
            f"Reward {reward_sum} should not include heavy penalty when stock sold out"


# ---------------------------------------------------------------------------
# 5. Observation bounds
# ---------------------------------------------------------------------------

class TestObservationBounds:
    def test_all_observations_in_bounds(self):
        env = DynamicPricingEnv(total_days=50, seed=123)
        obs, _ = env.reset()
        assert env.observation_space.contains(obs), \
            f"Initial obs {obs} outside bounds"
        for _ in range(200):
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                break
            assert env.observation_space.contains(obs), \
                f"Obs {obs} outside bounds at day {env.current_day}"

    def test_stock_normalized_between_zero_and_one(self, env_default):
        env_default.reset()
        for _ in range(50):
            obs, _, terminated, truncated, _ = env_default.step(env_default.action_space.sample())
            if terminated or truncated:
                break
            assert 0.0 <= obs[1] <= 1.0, f"Stock ratio {obs[1]} out of [0,1]"

    def test_day_normalized_between_zero_and_one(self, env_default):
        env_default.reset()
        for _ in range(50):
            obs, _, terminated, truncated, _ = env_default.step(env_default.action_space.sample())
            if terminated or truncated:
                break
            assert 0.0 <= obs[0] <= 1.0, f"Day ratio {obs[0]} out of [0,1]"


# ---------------------------------------------------------------------------
# 6. Action / observation spaces
# ---------------------------------------------------------------------------

class TestSpaces:
    def test_action_space_type_and_size(self):
        env = DynamicPricingEnv(price_levels=[0.5, 0.75, 1.0, 1.25, 1.5])
        assert env.action_space.n == 5

    def test_observation_space_shape(self, env_default):
        assert env_default.observation_space.shape == (3,)

    def test_observation_space_low_high(self, env_default):
        np.testing.assert_array_equal(env_default.observation_space.low, np.array([0.0, 0.0, 0.0]))
        np.testing.assert_array_equal(env_default.observation_space.high, np.array([1.0, 1.0, 1.0]))


# ---------------------------------------------------------------------------
# 7. Calibration check (CRITICAL)
# ---------------------------------------------------------------------------

class TestCalibration:
    def test_max_expected_demand_exceeds_max_stock(self):
        """At the lowest price, total expected demand must exceed max_stock.
        Otherwise 'sell all stock' is mathematically impossible."""
        env = DynamicPricingEnv(
            total_days=30, max_stock=50,
            base_price=100.0,
            price_levels=[0.5, 0.75, 1.0, 1.25, 1.5],
            base_demand=3.0,
            demand_elasticity=1.5,
        )
        lowest_price = env.price_levels[0]
        # Expected daily demand at lowest price (deterministic part, no noise)
        expected_daily = env.base_demand * (env.base_price / lowest_price) ** env.demand_elasticity
        total_expected = expected_daily * env.total_days

        assert total_expected > env.max_stock, (
            f"CALIBRATION FAILURE: at lowest price {lowest_price}, "
            f"total expected demand = {total_expected:.1f} <= max_stock = {env.max_stock}. "
            f"The agent cannot possibly clear inventory — the problem is unsolvable."
        )

    def test_highest_price_does_not_guarantee_sellout(self):
        """At the highest price, demand should be modest — agent must work for margin."""
        env = DynamicPricingEnv(
            total_days=30, max_stock=50,
            base_price=100.0,
            price_levels=[0.5, 0.75, 1.0, 1.25, 1.5],
            base_demand=3.0,
            demand_elasticity=1.5,
        )
        highest_price = env.base_price * env.price_levels[-1]
        expected_daily = env.base_demand * (env.base_price / highest_price) ** env.demand_elasticity
        total_expected = expected_daily * env.total_days

        assert total_expected < env.max_stock * 1.5, (
            f"At highest price {highest_price}, total expected demand {total_expected:.1f} "
            f"is so high the problem is trivial — agent can just set max price and sell out."
        )


# ---------------------------------------------------------------------------
# 8. Reward components
# ---------------------------------------------------------------------------

class TestRewardComponents:
    def test_revenue_positive_when_sales_occur(self):
        env = DynamicPricingEnv(total_days=10, seed=42)
        env.reset()
        _, reward, _, _, _ = env.step(env.action_space.sample())
        # With base_demand=3.0 and max_stock=50, some sales should happen
        assert reward > -1.0, "First-step reward should not be heavily negative"

    def test_holding_cost_applied_each_step(self):
        env = DynamicPricingEnv(
            total_days=5, max_stock=10,
            base_demand=0.0,           # no demand
            holding_cost_per_unit=1.0, # high holding cost
            seed=42,
        )
        env.reset()
        rewards = []
        for _ in range(5):
            _, reward, terminated, truncated, _ = env.step(2)
            rewards.append(reward)
            if terminated or truncated:
                break
        # Each day: revenue=0, holding_cost=-10, so reward ≈ -10/day
        assert all(r <= -9.0 for r in rewards[:-1]), \
            f"Daily rewards {rewards} should reflect holding costs on unsold stock"
