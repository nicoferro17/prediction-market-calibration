"""Offline mathematical tests for reliability curves, ECE/MCE/RMSCE, and Spiegelhalter z-test."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest

from pm_quant.evaluation.calibration import (
    expected_calibration_error,
    reliability_curve,
    spiegelhalter_z_test,
)
from pm_quant.evaluation.scoring import murphy_decomposition
from pm_quant.evaluation.types import ReliabilityCurve, SpiegelhalterResult


class TestReliabilityCurveAndCalibrationErrors:
    """Coherence with Murphy REL, norm ordering, and tie/empty-bin handling."""

    @pytest.mark.parametrize("strategy", ["uniform", "quantile"])
    @pytest.mark.parametrize("n_bins", [4, 10, 20])
    def test_rmsce_squared_equals_murphy_reliability_and_norm_ordering(
        self,
        strategy: Any,
        n_bins: int,
    ) -> None:
        rng = np.random.default_rng(777)
        p = rng.beta(1.5, 1.5, size=500)
        # Slightly overconfident true DGP
        true_prob = np.clip(0.15 + 0.70 * p, 0.01, 0.99)
        y = rng.binomial(1, true_prob).astype(np.float64)

        curve = reliability_curve(y, p, n_bins=n_bins, strategy=strategy)
        murphy = murphy_decomposition(y, p, n_bins=n_bins, strategy=strategy)

        assert isinstance(curve, ReliabilityCurve)
        assert curve.strategy == strategy
        assert curve.n_bins_requested == n_bins
        assert curve.n_obs == 500
        assert len(curve.bins) == murphy.n_non_empty_bins

        # Exact mathematical identity: RMSCE^2 == Murphy REL
        assert abs((curve.rmsce**2) - murphy.reliability) < 1e-12

        # Norm ordering / Jensen inequality: 0 <= ECE <= RMSCE <= MCE <= 1
        assert 0.0 <= curve.ece <= curve.rmsce + 1e-15
        assert curve.rmsce <= curve.mce + 1e-15
        assert curve.mce <= 1.0 + 1e-15

        # Direct wrapper parity
        assert expected_calibration_error(y, p, n_bins=n_bins, strategy=strategy) == curve.ece

        # Bin invariants: weights sum to 1, counts sum to N, binomial SE exact
        assert sum(b.count for b in curve.bins) == 500
        assert abs(sum(b.weight for b in curve.bins) - 1.0) < 1e-12
        for idx, b in enumerate(curve.bins):
            assert b.bin_index == idx
            assert b.count >= 1
            assert b.lower_edge <= b.mean_pred + 1e-12
            assert b.mean_pred <= b.upper_edge + 1e-12
            expected_se = math.sqrt(b.empirical_freq * (1.0 - b.empirical_freq) / b.count)
            assert abs(b.std_err - expected_se) < 1e-12

    def test_perfect_and_opposite_calibration_limits(self) -> None:
        # Exactly calibrated in every bin:
        # bin 0.25 has 1/4 ones; bin 0.75 has 3/4 ones
        p_cal = [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75]
        y_cal = [1, 0, 0, 0, 1, 1, 1, 0]
        curve_cal = reliability_curve(y_cal, p_cal, n_bins=10, strategy="uniform")
        assert curve_cal.ece == pytest.approx(0.0, abs=1e-15)
        assert curve_cal.mce == pytest.approx(0.0, abs=1e-15)
        assert curve_cal.rmsce == pytest.approx(0.0, abs=1e-15)

        # Opposite predictions: p=1 with y=0 -> ECE == MCE == RMSCE == 1
        curve_opp = reliability_curve([0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0], n_bins=10)
        assert curve_opp.ece == pytest.approx(1.0, abs=1e-15)
        assert curve_opp.mce == pytest.approx(1.0, abs=1e-15)
        assert curve_opp.rmsce == pytest.approx(1.0, abs=1e-15)

    def test_heavy_quantile_ties_and_empty_uniform_bins_produce_no_nans(self) -> None:
        # 50% of forecasts tied at 0.50; leaves empty bins under uniform 10-bin grid
        p = np.array([0.15, 0.18, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.82, 0.88], dtype=float)
        y = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 1], dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            curve_q = reliability_curve(y, p, n_bins=10, strategy="quantile")
            curve_u = reliability_curve(y, p, n_bins=10, strategy="uniform")

        for curve in (curve_q, curve_u):
            assert math.isfinite(curve.ece)
            assert math.isfinite(curve.mce)
            assert math.isfinite(curve.rmsce)
            assert abs(sum(b.weight for b in curve.bins) - 1.0) < 1e-12
            assert sum(b.count for b in curve.bins) == len(y)
            assert all(b.count >= 1 and math.isfinite(b.std_err) for b in curve.bins)

        # Uniform 10-bin grid has only 3 populated bins ([0.1,0.2), [0.5,0.6), [0.8,0.9))
        assert len(curve_u.bins) == 3

        # Constant forecasts under quantile binning -> single bin, no NaNs
        curve_const = reliability_curve(y, np.full_like(p, 0.5), n_bins=10, strategy="quantile")
        assert len(curve_const.bins) == 1
        assert curve_const.bins[0].weight == pytest.approx(1.0, abs=1e-15)

    def test_uniform_exact_decimal_boundaries_match_grid_for_10_and_20_bins(self) -> None:
        # Regression test: np.linspace(0, 1, 11) previously mis-binned 0.3, 0.6, and 0.7
        # into the preceding bin due to float64 rounding (0.30000000000000004 > 0.3).
        p_10 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
        y_10 = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1], dtype=np.float64)
        curve_10 = reliability_curve(y_10, p_10, n_bins=10, strategy="uniform")
        assert len(curve_10.bins) == 9
        for k, b in enumerate(curve_10.bins, start=1):
            assert b.count == 1
            assert b.lower_edge == pytest.approx(k / 10.0, abs=1e-15)
            assert b.upper_edge == pytest.approx((k + 1) / 10.0, abs=1e-15)
            assert b.mean_pred == pytest.approx(k / 10.0, abs=1e-15)

        murphy_10 = murphy_decomposition(y_10, p_10, n_bins=10, strategy="uniform")
        assert murphy_10.n_non_empty_bins == 9
        assert abs(murphy_10.within_bin_residual) < 1e-15

        # Also verify 20-bin decimal edges (0.15, 0.30, 0.35, 0.60, 0.70, 0.85, 0.95)
        p_20 = np.array([0.15, 0.30, 0.35, 0.60, 0.70, 0.85, 0.95], dtype=np.float64)
        y_20 = np.array([0, 0, 1, 1, 1, 1, 1], dtype=np.float64)
        curve_20 = reliability_curve(y_20, p_20, n_bins=20, strategy="uniform")
        assert len(curve_20.bins) == 7
        for expected_p, b in zip(p_20, curve_20.bins, strict=True):
            assert b.count == 1
            assert b.lower_edge == pytest.approx(float(expected_p), abs=1e-15)
            assert b.mean_pred == pytest.approx(float(expected_p), abs=1e-15)

    def test_invalid_strategy_and_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="strategy"):
            reliability_curve([0, 1], [0.2, 0.8], strategy="exact")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n_bins"):
            reliability_curve([0, 1], [0.2, 0.8], n_bins=0)
        with pytest.raises(ValueError, match="finite"):
            expected_calibration_error([0, 1], [0.2, float("nan")])


class TestSpiegelhalterZTest:
    """Closed-form verification, degenerate Var_0=0 safety, and statistical power."""

    def test_hand_computed_closed_form_example(self) -> None:
        y = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        p = np.array([0.8, 0.2, 0.7, 0.4], dtype=np.float64)

        # Manual computation:
        # (p - y)^2 = [0.04, 0.04, 0.09, 0.16] -> BS = 0.33 / 4 = 0.0825
        # p*(1-p)   = [0.16, 0.16, 0.21, 0.24] -> E_0 = 0.77 / 4 = 0.1925
        # (1-2p)^2  = [0.36, 0.36, 0.16, 0.04]
        # sum((1-2p)^2 * p*(1-p)) = 0.0576 + 0.0576 + 0.0336 + 0.0096 = 0.1584
        # Var_0 = 0.1584 / 16 = 0.0099
        expected_bs = 0.0825
        expected_e0 = 0.1925
        expected_var0 = 0.1584 / 16.0
        expected_std0 = math.sqrt(expected_var0)
        expected_z = (expected_bs - expected_e0) / expected_std0

        res = spiegelhalter_z_test(y, p)
        assert isinstance(res, SpiegelhalterResult)
        assert res.is_degenerate is False
        assert res.n_obs == 4
        assert res.brier_score == pytest.approx(expected_bs, abs=1e-12)
        assert res.expected_brier_null == pytest.approx(expected_e0, abs=1e-12)
        assert res.variance_null == pytest.approx(expected_var0, abs=1e-12)
        assert res.std_null == pytest.approx(expected_std0, abs=1e-12)
        assert res.z_stat == pytest.approx(expected_z, abs=1e-12)
        assert 0.0 < res.p_value < 1.0
        # Two-sided check: flipping sign of z must yield identical p_value
        assert res.p_value == pytest.approx(
            2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(expected_z) / math.sqrt(2.0)))), abs=1e-12
        )

    @pytest.mark.parametrize(
        "p_degen",
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.5, 1.0, 0.5],
        ],
    )
    def test_degenerate_zero_variance_returns_nan_without_crash(self, p_degen: list[float]) -> None:
        y = [0, 1, 1, 0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = spiegelhalter_z_test(y, p_degen)

        assert res.is_degenerate is True
        assert res.std_null == 0.0
        assert res.variance_null <= 1e-30
        assert math.isnan(res.z_stat)
        assert math.isnan(res.p_value)
        assert res.n_obs == 4

    def test_calibrated_vs_overconfident_and_underconfident_samples(self) -> None:
        rng = np.random.default_rng(4242)
        n = 5000
        p_true = rng.uniform(0.05, 0.95, size=n)
        y = rng.binomial(1, p_true).astype(np.float64)

        # Well-calibrated sample: fail to reject H_0
        res_cal = spiegelhalter_z_test(y, p_true)
        assert res_cal.is_degenerate is False
        assert res_cal.p_value > 0.05

        # Overconfident forecasts pushed toward 0/1 -> BS > E_0 -> z_stat > 0, p < 1e-4
        logits = np.log(p_true / (1.0 - p_true))
        p_over = 1.0 / (1.0 + np.exp(-2.0 * logits))
        res_over = spiegelhalter_z_test(y, p_over)
        assert res_over.is_degenerate is False
        assert res_over.z_stat > 0.0
        assert res_over.p_value < 1e-4

        # Underconfident forecasts shrunk toward 0.5 -> BS < E_0 -> z_stat < 0, p < 1e-4
        p_under = 1.0 / (1.0 + np.exp(-0.5 * logits))
        res_under = spiegelhalter_z_test(y, p_under)
        assert res_under.is_degenerate is False
        assert res_under.z_stat < 0.0
        assert res_under.p_value < 1e-4
