"""Environment tests — written BEFORE the implementation (TDD).

Phase 1 (roadmap_2.md): new RED tests for the regime-randomized env.
"""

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


@pytest.fixture
def env_randomized():
    """Regime-randomized env: base_demand drawn per-reset from [demand_low, demand_high].

    demand_high=4.0 (not 6.0) so that high-regime × high-price does NOT trivialize
    the problem — see TestTwoEndCalibration. This is the v2 default config.
    """
    return DynamicPricingEnv(
        total_days=30, max_stock=50,
        base_price=100.0,
        price_levels=[0.5, 0.75, 1.0, 1.25, 1.5],
        demand_low=2.0, demand_high=4.0,
        demand_elasticity=1.5,
        seed=42,
    )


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


# ===========================================================================
# Phase 1 (roadmap_2.md) — regime-randomization tests.
#
# These expect new behavior: base_demand is drawn per reset() from
# [demand_low, demand_high]; _expected_demands is refreshed each reset;
# the demand-normalization scale is a single FIXED constant computed once in
# __init__ from the highest-possible regime (so the regime stays observable).
# All tests below must currently FAIL against the unchanged env (RED).
# ===========================================================================


# ---------------------------------------------------------------------------
# 9. base_demand randomization across resets (regime)
# ---------------------------------------------------------------------------

class TestBaseDemandRandomization:
    def test_different_seeds_give_different_base_demand(self, env_randomized):
        """Two resets with different seeds must (with overwhelming probability)
        produce different base_demand values — i.e. the regime varies per episode."""
        env_randomized.reset(seed=1)
        d1 = env_randomized.base_demand
        env_randomized.reset(seed=9999)
        d2 = env_randomized.base_demand
        assert d1 != d2, (
            f"base_demand should vary across episodes, got {d1} == {d2}"
        )

    def test_same_seed_reproduces_base_demand(self, env_randomized):
        """Same seed => identical regime (reproducibility for paired evaluation)."""
        env_randomized.reset(seed=7)
        d1 = env_randomized.base_demand
        env_randomized.reset(seed=7)
        d2 = env_randomized.base_demand
        assert d1 == d2, f"Same seed must reproduce base_demand ({d1} vs {d2})"

    def test_base_demand_within_configured_range(self, env_randomized):
        """All sampled regimes must lie in [demand_low, demand_high]."""
        lo, hi = env_randomized.demand_low, env_randomized.demand_high
        for s in range(200):
            env_randomized.reset(seed=s)
            assert lo <= env_randomized.base_demand <= hi, (
                f"base_demand {env_randomized.base_demand} out of [{lo}, {hi}]"
            )


# ---------------------------------------------------------------------------
# 10. Regime is constant within an episode (no drift mid-episode)
# ---------------------------------------------------------------------------

class TestRegimeConstantWithinEpisode:
    def test_base_demand_unchanged_during_steps(self, env_randomized):
        """Once drawn at reset(), base_demand must not change between steps."""
        env_randomized.reset(seed=5)
        d0 = env_randomized.base_demand
        for _ in range(env_randomized.total_days):
            _, _, terminated, truncated, _ = env_randomized.step(0)
            assert env_randomized.base_demand == d0, (
                "base_demand drifted within an episode — regime must be fixed"
            )
            if terminated or truncated:
                break


# ---------------------------------------------------------------------------
# 11. 🔪 _expected_demands refreshed after reset (silent killer #1)
# ---------------------------------------------------------------------------

class TestExpectedDemandsFreshness:
    def test_expected_demands_match_current_base_demand(self, env_randomized):
        """After reset(), _expected_demands must equal
        base_demand * (base_price / _prices) ** elasticity using the CURRENT
        (just-drawn) base_demand — not a stale __init__ copy."""
        for s in (1, 2, 3, 42, 99):
            env_randomized.reset(seed=s)
            expected = (
                env_randomized.base_demand
                * (env_randomized.base_price / env_randomized._prices)
                ** env_randomized.demand_elasticity
            )
            np.testing.assert_array_almost_equal(
                env_randomized._expected_demands, expected, decimal=6,
                err_msg=f"seed={s}: _expected_demands stale after reset()",
            )

    def test_expected_demands_change_with_regime(self, env_randomized):
        """Two resets yielding different base_demand must produce
        different _expected_demands vectors (scales linearly with base_demand)."""
        env_randomized.reset(seed=1)
        ed1 = env_randomized._expected_demands.copy()
        d1 = env_randomized.base_demand

        # find a seed that gives a genuinely different regime
        for s in range(2, 50):
            env_randomized.reset(seed=s)
            if env_randomized.base_demand != d1:
                break
        else:
            pytest.fail("Could not find two seeds with different base_demand")

        assert not np.allclose(ed1, env_randomized._expected_demands), (
            "_expected_demands did not change despite a new regime — stale cache"
        )


# ---------------------------------------------------------------------------
# 12. 🔪 Fixed (regime-independent) demand-normalization scale
#     (silent killer #2)
# ---------------------------------------------------------------------------

class TestFixedNormalizationScale:
    def test_max_expected_demand_uses_high_regime_bound(self, env_randomized):
        """The normalization denominator must be computed from the highest-possible
        regime (demand_high × lowest-price factor), NOT from the per-episode
        base_demand. Therefore it must be constant across resets."""
        first = env_randomized.max_expected_demand
        for s in range(1, 50):
            env_randomized.reset(seed=s)
            assert env_randomized.max_expected_demand == first, (
                f"max_expected_demand changed across resets: "
                f"{first} vs {env_randomized.max_expected_demand} (seed={s}) "
                f"— scale must be regime-independent"
            )

    def test_same_absolute_demand_same_normalized_value(self, env_randomized):
        """🔪 Same absolute last_demand under different regimes must map to the
        SAME normalized value (i.e. normalization is NOT regime-relative)."""
        env_randomized.reset(seed=1)
        env_randomized.last_demand = 10.0
        norm_first = env_randomized._obs()[2]

        # find a reset that yields a genuinely different regime
        d1 = env_randomized.base_demand
        for s in range(2, 50):
            env_randomized.reset(seed=s)
            if env_randomized.base_demand != d1:
                break
        else:
            pytest.fail("Could not find two seeds with different base_demand")

        env_randomized.last_demand = 10.0
        norm_other = env_randomized._obs()[2]

        assert abs(norm_first - norm_other) < 1e-6, (
            f"Same absolute demand (10.0) normalized differently across regimes: "
            f"{norm_first} vs {norm_other} — regime is leaking into the scale"
        )

    def test_different_absolute_demand_different_normalized_value(self, env_randomized):
        """Different absolute last_demand values must produce different normalized
        values — the absolute demand level (hence the regime) must be readable
        from the observation."""
        env_randomized.reset(seed=3)
        scale = env_randomized.max_expected_demand

        env_randomized.last_demand = 0.3 * scale
        low_norm = env_randomized._obs()[2]

        env_randomized.last_demand = 0.8 * scale
        high_norm = env_randomized._obs()[2]

        assert high_norm > low_norm, (
            "Larger absolute demand must yield larger normalized demand; "
            f"{low_norm} vs {high_norm}"
        )


# ---------------------------------------------------------------------------
# 13. Two-end calibration across the regime range
# ---------------------------------------------------------------------------

class TestTwoEndCalibration:
    def test_lowest_regime_lowest_price_can_clear_stock(self):
        """At the LOWEST regime × LOWEST price, total expected demand must exceed
        max_stock — otherwise selling out is mathematically impossible."""
        env = DynamicPricingEnv(
            total_days=30, max_stock=50, base_price=100.0,
            price_levels=[0.5, 0.75, 1.0, 1.25, 1.5],
            demand_low=2.0, demand_high=4.0, demand_elasticity=1.5,
            seed=0,
        )
        lowest_price = env.base_price * env.price_levels[0]
        expected_daily = env.demand_low * (env.base_price / lowest_price) ** env.demand_elasticity
        total_expected = expected_daily * env.total_days
        assert total_expected > env.max_stock, (
            f"Low regime × low price can't clear stock: total_expected={total_expected:.1f} "
            f"<= max_stock={env.max_stock}"
        )

    def test_highest_regime_highest_price_not_trivial(self):
        """At the HIGHEST regime × HIGHEST price, total expected demand must stay
        below ~1.5× max_stock — otherwise the problem is trivial (just set the
        highest price and sell out effortlessly)."""
        env = DynamicPricingEnv(
            total_days=30, max_stock=50, base_price=100.0,
            price_levels=[0.5, 0.75, 1.0, 1.25, 1.5],
            demand_low=2.0, demand_high=4.0, demand_elasticity=1.5,
            seed=0,
        )
        highest_price = env.base_price * env.price_levels[-1]
        expected_daily = env.demand_high * (env.base_price / highest_price) ** env.demand_elasticity
        total_expected = expected_daily * env.total_days
        assert total_expected < 1.5 * env.max_stock, (
            f"High regime × high price trivializes the problem: "
            f"total_expected={total_expected:.1f} >= 1.5×max_stock={1.5*env.max_stock}"
        )


# ---------------------------------------------------------------------------
# 14. Gymnasium / SB3 API conformance
# ---------------------------------------------------------------------------

class TestGymnasiumApiConformance:
    def test_check_env_passes(self, env_randomized):
        """stable-baselines3 check_env validates the full Gymnasium contract
        (reset signature, step 5-tuple, space containment, RNG handling)."""
        from stable_baselines3.common.env_checker import check_env
        # Should not raise.
        check_env(env_randomized, warn=True)

    def test_reset_seeds_np_random(self, env_randomized):
        """super().reset(seed=) seeds self.np_random; calling reset(seed=s) twice
        should produce identical RNG streams (used by check_env)."""
        env_randomized.reset(seed=11)
        a = env_randomized.np_random.integers(0, 10**6)
        env_randomized.reset(seed=11)
        b = env_randomized.np_random.integers(0, 10**6)
        assert a == b, "reset(seed=s) must re-seed np_random reproducibly"
