"""Offline mathematical tests for Log-Loss (nats), KL-divergence, and the Kelly bridge."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from pm_quant.evaluation.scoring import (
    DEFAULT_LOG_LOSS_EPS,
    binary_entropy,
    frictionless_kelly_growth_rate,
    kl_divergence_bernoulli,
    kl_kelly_bridge,
    log_loss,
    log_loss_per_obs,
)
from pm_quant.evaluation.types import KLKellyBridgeResult


class TestLogLossLimitsAndStability:
    """Numerical limits, boundary safety (p -> 0/1), and monotonicity of Log-Loss."""

    def test_log_loss_constant_half_equals_ln_two_in_nats(self) -> None:
        y = np.array([0, 1, 1, 0, 1, 0], dtype=np.float64)
        p = np.full_like(y, 0.5)
        assert abs(log_loss(y, p) - math.log(2.0)) < 1e-12
        np.testing.assert_allclose(log_loss_per_obs(y, p), math.log(2.0), atol=1e-12)

    def test_perfect_and_opposite_predictions_under_default_eps(self) -> None:
        eps = DEFAULT_LOG_LOSS_EPS
        y = np.array([0, 1, 0, 1], dtype=np.float64)

        # Perfect forecast -> -ln(1 - eps) ~ eps (~0)
        perfect_losses = log_loss_per_obs(y, y, eps=eps)
        expected_perfect = -math.log(1.0 - eps)
        np.testing.assert_allclose(perfect_losses, expected_perfect, rtol=0.0, atol=1e-15)
        assert log_loss(y, y, eps=eps) < 1e-14

        # Opposite forecast -> exact -ln(eps) symmetrically for both (y=1, p=0) and (y=0, p=1)
        opposite_losses = log_loss_per_obs(y, 1.0 - y, eps=eps)
        expected_opposite = -math.log(eps)
        np.testing.assert_allclose(opposite_losses, expected_opposite, rtol=0.0, atol=1e-12)
        assert math.isfinite(log_loss(y, 1.0 - y, eps=eps))
        assert log_loss(y, 1.0 - y, eps=eps) == pytest.approx(expected_opposite, abs=1e-12)

    def test_extreme_probabilities_zero_warnings_no_nan_and_eps_monotonicity(self) -> None:
        extreme_p = np.array(
            [0.0, 1e-16, 1e-12, 1e-6, 1.0 - 1e-6, 1.0 - 1e-12, 1.0 - 1e-16, 1.0],
            dtype=np.float64,
        )
        max_bound = -math.log(DEFAULT_LOG_LOSS_EPS)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for outcome in (0, 1):
                y = np.full(extreme_p.shape, outcome, dtype=np.float64)
                losses = log_loss_per_obs(y, extreme_p)
                assert np.all(np.isfinite(losses))
                assert np.all(losses >= 0.0)
                assert np.all(losses <= max_bound + 1e-12)

        # Exact symmetry LogLoss(y, p) == LogLoss(1 - y, 1 - p)
        y_mix = np.array([1, 0, 1, 0], dtype=np.float64)
        p_mix = np.array([0.0, 1.0, 1e-6, 1.0 - 1e-6], dtype=np.float64)
        np.testing.assert_allclose(
            log_loss_per_obs(y_mix, p_mix),
            log_loss_per_obs(1.0 - y_mix, 1.0 - p_mix),
            atol=1e-12,
        )

        # Strict monotonicity with respect to eps on extreme errors (smaller eps -> larger penalty)
        loss_eps_large = log_loss([1, 0], [0.0, 1.0], eps=1e-6)
        loss_eps_small = log_loss([1, 0], [0.0, 1.0], eps=1e-15)
        assert loss_eps_small > loss_eps_large
        assert loss_eps_large == pytest.approx(-math.log(1e-6), abs=1e-12)
        assert loss_eps_small == pytest.approx(-math.log(1e-15), abs=1e-12)

    @pytest.mark.parametrize(
        "bad_eps", [0.0, -1e-6, 1e-17, 1e-16, 0.5, 0.9, float("nan"), float("inf"), True]
    )
    def test_invalid_eps_raises_value_error(self, bad_eps: float) -> None:
        with pytest.raises(ValueError, match="eps"):
            log_loss([0, 1], [0.2, 0.8], eps=bad_eps)
        with pytest.raises(ValueError, match="eps"):
            kl_divergence_bernoulli([0.2, 0.8], [0.3, 0.7], eps=bad_eps)
        with pytest.raises(ValueError, match="eps"):
            kl_kelly_bridge([0.2, 0.8], [0.3, 0.7], eps=bad_eps)


class TestEntropyKLDivergenceAndKellyBridge:
    """Information-theoretic invariants and exact KL <-> frictionless Kelly equivalence."""

    def test_binary_entropy_bounds_and_boundaries(self) -> None:
        p = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            h = binary_entropy(p)

        assert h[0] == 0.0
        assert h[4] == 0.0
        assert abs(h[2] - math.log(2.0)) < 1e-15
        assert abs(h[1] - h[3]) < 1e-15
        assert np.all(h >= 0.0)
        assert np.all(h <= math.log(2.0) + 1e-15)

    def test_kl_gibbs_inequality_identity_asymmetry_and_boundaries(self) -> None:
        grid = np.linspace(0.01, 0.99, 49, dtype=np.float64)
        pp, qq = np.meshgrid(grid, grid)
        p_flat = pp.ravel()
        q_flat = qq.ravel()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kl_grid = kl_divergence_bernoulli(p_flat, q_flat)

        # Gibbs' inequality: D_KL >= 0 everywhere
        assert np.all(kl_grid >= 0.0)
        assert np.all(np.isfinite(kl_grid))

        # Identity D_KL(p || p) == 0 including endpoints 0 and 1
        p_with_ends = np.array([0.0, 0.1, 0.5, 0.9, 1.0], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_array_equal(
                kl_divergence_bernoulli(p_with_ends, p_with_ends),
                np.zeros_like(p_with_ends),
            )

        # Asymmetry for non-mirror pairs vs mirror symmetry p <-> 1-p
        kl_27 = float(kl_divergence_bernoulli([0.2], [0.7])[0])
        kl_72 = float(kl_divergence_bernoulli([0.7], [0.2])[0])
        assert abs(kl_27 - kl_72) > 0.04

        kl_28 = float(kl_divergence_bernoulli([0.2], [0.8])[0])
        kl_82 = float(kl_divergence_bernoulli([0.8], [0.2])[0])
        assert abs(kl_28 - kl_82) < 1e-12

        # Boundary convention: p_mkt in {0, 1} with p_true != p_mkt -> +inf without warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kl_bound = kl_divergence_bernoulli([0.5, 0.5, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0])
        assert math.isinf(kl_bound[0]) and kl_bound[0] > 0
        assert math.isinf(kl_bound[1]) and kl_bound[1] > 0
        assert kl_bound[2] == 0.0
        assert kl_bound[3] == 0.0

        # With eps clipping, boundary values become finite
        kl_clipped = kl_divergence_bernoulli([0.5, 0.5], [0.0, 1.0], eps=1e-12)
        assert np.all(np.isfinite(kl_clipped))
        assert np.all(kl_clipped > 0.0)

    def test_kl_kelly_exact_bridge_on_2d_grid_yes_and_no_sides(self) -> None:
        grid = np.linspace(0.02, 0.98, 49, dtype=np.float64)
        pp, qq = np.meshgrid(grid, grid)
        p_true = pp.ravel()
        p_mkt = qq.ravel()

        assert np.any(p_true > p_mkt)  # YES side covered
        assert np.any(p_true < p_mkt)  # NO side covered
        assert np.any(p_true == p_mkt)  # zero-edge diagonal covered

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kl_vals = kl_divergence_bernoulli(p_true, p_mkt)
            kelly_vals = frictionless_kelly_growth_rate(p_true, p_mkt)
            bridge = kl_kelly_bridge(p_true, p_mkt)

        assert isinstance(bridge, KLKellyBridgeResult)
        assert np.max(np.abs(kelly_vals - kl_vals)) < 1e-12
        assert bridge.max_abs_bridge_gap < 1e-12
        assert abs(bridge.mean_kelly_growth_rate - bridge.mean_kl_divergence) < 1e-12
        # Cross-entropy decomposition: H(p*, p_mkt) == H(p*) + D_KL(p* || p_mkt)
        assert (
            abs(bridge.mean_cross_entropy - (bridge.mean_entropy + bridge.mean_kl_divergence))
            < 1e-12
        )

    def test_kl_kelly_bridge_handles_deterministic_outcomes_and_boundaries(self) -> None:
        # p_true in {0, 1} with interior p_mkt -> f* == 1.0 (zero warnings, exact identity)
        p_true = np.array([0.0, 1.0, 0.0, 1.0, 0.5], dtype=np.float64)
        p_mkt = np.array([0.2, 0.2, 0.8, 0.8, 0.5], dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            bridge = kl_kelly_bridge(p_true, p_mkt)
        assert bridge.max_abs_bridge_gap < 1e-12
        assert abs(bridge.mean_entropy) < 0.2  # 4 deterministic rows + 1 at 0.5

        # Degenerate boundary market price p_mkt in {0, 1} -> both KL and Kelly give +inf
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kelly_inf = frictionless_kelly_growth_rate([0.4, 0.6, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0])
            bridge_inf = kl_kelly_bridge([0.4, 0.6, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0])
            bridge_clipped = kl_kelly_bridge([0.4, 0.6], [0.0, 1.0], eps=1e-9)

        assert math.isinf(kelly_inf[0]) and kelly_inf[0] > 0
        assert math.isinf(kelly_inf[1]) and kelly_inf[1] > 0
        assert kelly_inf[2] == 0.0
        assert kelly_inf[3] == 0.0
        assert bridge_inf.max_abs_bridge_gap == 0.0
        assert math.isfinite(bridge_clipped.mean_kl_divergence)
        assert bridge_clipped.max_abs_bridge_gap < 1e-12

    def test_clipped_kl_and_bridge_preserve_exact_yes_no_symmetry_at_default_eps(self) -> None:
        # Regression test: clipping only p_mkt and evaluating 1 - p_mkt_eff broke YES/NO symmetry
        # at default eps=1e-15 by ~8e-4 nats due to IEEE-754 cancellation near 1.0.
        eps = DEFAULT_LOG_LOSS_EPS
        p_true = np.array([0.0, 0.5, 0.2, 0.4, 0.0], dtype=np.float64)
        p_mkt = np.array([1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kl_fwd = kl_divergence_bernoulli(p_true, p_mkt, eps=eps)
            kl_rev = kl_divergence_bernoulli(1.0 - p_true, 1.0 - p_mkt, eps=eps)
            br_fwd = kl_kelly_bridge(p_true, p_mkt, eps=eps)
            br_rev = kl_kelly_bridge(1.0 - p_true, 1.0 - p_mkt, eps=eps)

        assert np.all(np.isfinite(kl_fwd))
        assert np.all(np.isfinite(kl_rev))
        np.testing.assert_allclose(kl_fwd, kl_rev, rtol=0.0, atol=1e-12)
        assert br_fwd.max_abs_bridge_gap < 1e-12
        assert br_rev.max_abs_bridge_gap < 1e-12
        assert br_fwd.mean_kl_divergence == pytest.approx(br_rev.mean_kl_divergence, abs=1e-12)
        assert br_fwd.mean_kelly_growth_rate == pytest.approx(
            br_rev.mean_kelly_growth_rate, abs=1e-12
        )
        assert br_fwd.mean_cross_entropy == pytest.approx(br_rev.mean_cross_entropy, abs=1e-12)
        assert br_fwd.mean_cross_entropy == pytest.approx(
            br_fwd.mean_entropy + br_fwd.mean_kl_divergence, abs=1e-12
        )

    def test_monte_carlo_expected_log_loss_reduction_matches_kl_and_kelly(self) -> None:
        rng = np.random.default_rng(202612)
        n_draws = 150_000
        # Test both YES-edge (p* > p_mkt) and NO-edge (p* < p_mkt)
        for p_star_val, p_mkt_val in ((0.72, 0.55), (0.28, 0.45)):
            p_star = np.full(n_draws, p_star_val, dtype=np.float64)
            p_mkt = np.full(n_draws, p_mkt_val, dtype=np.float64)
            y = rng.binomial(1, p_star_val, size=n_draws).astype(np.float64)

            empirical_excess_ll = log_loss(y, p_mkt) - log_loss(y, p_star)
            exact_kl = float(kl_divergence_bernoulli([p_star_val], [p_mkt_val])[0])
            exact_kelly = float(frictionless_kelly_growth_rate([p_star_val], [p_mkt_val])[0])

            assert abs(exact_kl - exact_kelly) < 1e-12
            assert abs(empirical_excess_ll - exact_kl) < 5e-3

    def test_mismatched_lengths_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            kl_divergence_bernoulli([0.2, 0.8], [0.5])
        with pytest.raises(ValueError, match="same length"):
            frictionless_kelly_growth_rate([0.2], [0.5, 0.5])
        with pytest.raises(ValueError, match="same length"):
            kl_kelly_bridge([0.2], [0.5, 0.5])
