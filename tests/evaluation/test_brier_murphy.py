"""Offline mathematical test suite for Brier Score, BSS, and Murphy decomposition."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import numpy as np
import polars as pl
import pytest

from pm_quant.evaluation.scoring import (
    brier_score,
    brier_score_per_obs,
    brier_skill_score,
    murphy_decomposition,
)
from pm_quant.evaluation.types import (
    MurphyDecomposition,
    validate_binary_forecasts,
    validate_probabilities,
)


class TestInputValidation:
    """Strict input contract tests for binary outcomes and probability forecasts."""

    def test_accepts_polars_decimal_and_uint8_series(self) -> None:
        y = pl.Series("outcome_y", [0, 1, 1, 0], dtype=pl.UInt8)
        p = pl.Series(
            "p_mkt",
            [Decimal("0.100000"), Decimal("0.850000"), Decimal("0.600000"), Decimal("0.250000")],
            dtype=pl.Decimal(12, 6),
        )
        y_arr, p_arr = validate_binary_forecasts(y, p)
        assert y_arr.dtype == np.float64
        assert p_arr.dtype == np.float64
        np.testing.assert_allclose(y_arr, [0.0, 1.0, 1.0, 0.0], atol=0.0)
        np.testing.assert_allclose(p_arr, [0.10, 0.85, 0.60, 0.25], atol=1e-12)

    def test_accepts_python_decimal_sequences_and_numpy_arrays(self) -> None:
        y: list[int | Decimal] = [Decimal("0"), Decimal("1"), 0, 1]
        p = [Decimal("0.0"), Decimal("1.0"), Decimal("0.25"), Decimal("0.75")]
        y_arr, p_arr = validate_binary_forecasts(y, p)
        np.testing.assert_allclose(y_arr, [0.0, 1.0, 0.0, 1.0])
        np.testing.assert_allclose(p_arr, [0.0, 1.0, 0.25, 0.75])

        y_obj = np.array([Decimal("1"), Decimal("0")], dtype=object)
        p_obj = np.array([Decimal("0.7"), Decimal("0.3")], dtype=object)
        y_arr2, p_arr2 = validate_binary_forecasts(y_obj, p_obj)
        np.testing.assert_allclose(y_arr2, [1.0, 0.0])
        np.testing.assert_allclose(p_arr2, [0.7, 0.3])

    def test_rejects_empty_and_mismatched_lengths(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            validate_binary_forecasts([], [])
        with pytest.raises(ValueError, match="non-empty"):
            validate_binary_forecasts(np.array([], dtype=np.float64), np.array([], dtype=float))
        with pytest.raises(ValueError, match="same length"):
            validate_binary_forecasts([0, 1], [0.5])

    @pytest.mark.parametrize(
        ("y", "p", "pattern"),
        [
            ([0, 1], [0.5, float("nan")], "finite"),
            ([0, 1], [0.5, float("inf")], "finite"),
            ([0, 1], [0.5, float("-inf")], "finite"),
            ([0, float("nan")], [0.5, 0.5], "finite"),
            ([0, 1], [Decimal("0.5"), Decimal("NaN")], "finite"),
            ([0, 1], [-0.01, 0.5], r"\[0\.0, 1\.0\]"),
            ([0, 1], [0.5, 1.01], r"\[0\.0, 1\.0\]"),
            ([0.5, 1.0], [0.5, 0.5], "binary"),
            ([-1, 1], [0.5, 0.5], "binary"),
            ([2, 0], [0.5, 0.5], "binary"),
            ([True, False], [0.5, 0.5], "boolean"),
            ([0, 1], [True, False], "boolean"),
            (np.array([True, False]), np.array([0.5, 0.5]), "boolean"),
            (pl.Series([True, False]), pl.Series([0.5, 0.5]), "Boolean"),
            (pl.Series([0, None]), pl.Series([0.5, 0.5]), "null"),
            (pl.Series([0, 1]), pl.Series([0.5, None]), "null"),
            ([0, None], [0.5, 0.5], "null"),
            ("01", [0.5, 0.5], "1D numeric"),
            (np.array([[0, 1]]), np.array([[0.5, 0.5]]), "1-dimensional"),
            (pl.Series(["0", "1"]), pl.Series([0.5, 0.5]), "unsupported Polars dtype"),
            (np.array(["a", "b"]), np.array([0.5, 0.5]), "unsupported numpy dtype"),
            ([0, 1], np.array([0.2 + 1j, 0.8 - 1j]), "unsupported numpy dtype"),
            ([0, "1"], [0.5, 0.5], "unsupported element type"),
        ],
    )
    def test_rejects_invalid_inputs(self, y: Any, p: Any, pattern: str) -> None:
        with pytest.raises(ValueError, match=pattern):
            validate_binary_forecasts(y, p)

    def test_rejects_non_container_and_polars_object_series(self) -> None:
        with pytest.raises(ValueError, match="1D Sequence"):
            validate_probabilities(42)  # type: ignore[arg-type]

        s_obj = pl.Series("p", [Decimal("0.2"), Decimal("0.8")], dtype=pl.Object)
        np.testing.assert_allclose(validate_probabilities(s_obj), [0.2, 0.8])


class TestBrierAndSkillScore:
    """Algebraic limits and edge cases for Brier Score and Brier Skill Score."""

    def test_brier_limits_perfect_opposite_climatology_and_half(self) -> None:
        y = np.array([0, 1, 1, 0, 1], dtype=np.float64)

        # Perfect forecasts: p == y -> BS == 0, REL == 0, RES == UNC
        assert brier_score(y, y) == 0.0
        np.testing.assert_array_equal(brier_score_per_obs(y, y), np.zeros_like(y))
        decomp_perf = murphy_decomposition(y, y, strategy="exact")
        assert decomp_perf.brier_score == 0.0
        assert decomp_perf.reliability == 0.0
        assert abs(decomp_perf.resolution - decomp_perf.uncertainty) < 1e-12
        assert brier_skill_score(y, y) == pytest.approx(1.0, abs=1e-12)

        # Opposite forecasts: p == 1 - y -> BS == 1
        assert brier_score(y, 1.0 - y) == 1.0
        np.testing.assert_array_equal(brier_score_per_obs(y, 1.0 - y), np.ones_like(y))

        # Climatology forecast: p == y_bar -> REL == 0, RES == 0, BS == UNC, BSS == 0
        y_bar = float(np.mean(y))
        p_clim = np.full_like(y, y_bar)
        decomp_clim = murphy_decomposition(y, p_clim, strategy="exact")
        assert decomp_clim.reliability == pytest.approx(0.0, abs=1e-15)
        assert decomp_clim.resolution == pytest.approx(0.0, abs=1e-15)
        assert decomp_clim.brier_score == pytest.approx(decomp_clim.uncertainty, abs=1e-15)
        assert brier_skill_score(y, p_clim) == pytest.approx(0.0, abs=1e-15)

        # Constant 0.5 forecast -> BS == 0.25 exactly for any binary y
        p_half = np.full_like(y, 0.5)
        assert brier_score(y, p_half) == pytest.approx(0.25, abs=1e-15)

    def test_bss_with_explicit_reference_and_degenerate_bs_ref_zero(self) -> None:
        y = [0, 1, 0, 1]
        p_model = [0.1, 0.9, 0.2, 0.8]
        p_ref = [0.5, 0.5, 0.5, 0.5]
        expected_bss = 1.0 - brier_score(y, p_model) / 0.25
        assert brier_skill_score(y, p_model, p_ref=p_ref) == pytest.approx(expected_bss, abs=1e-15)

        # All y == 1 -> UNC == 0 -> climatology BSS raises ValueError
        y_all_one = [1, 1, 1, 1]
        p_some = [0.8, 0.9, 0.7, 0.95]
        decomp_all_one = murphy_decomposition(y_all_one, p_some, strategy="exact")
        assert decomp_all_one.uncertainty == 0.0
        assert decomp_all_one.resolution == 0.0
        with pytest.raises(ValueError, match="Reference Brier score is zero"):
            brier_skill_score(y_all_one, p_some)

        # Explicit non-perfect p_ref still works even when all y == 1
        bss_vs_half = brier_skill_score(y_all_one, p_some, p_ref=[0.5, 0.5, 0.5, 0.5])
        assert bss_vs_half == pytest.approx(1.0 - brier_score(y_all_one, p_some) / 0.25, abs=1e-15)

        # Explicit perfect p_ref (BS_ref == 0) raises ValueError
        with pytest.raises(ValueError, match="Reference Brier score is zero"):
            brier_skill_score(y, p_model, p_ref=y)


class TestMurphyDecomposition:
    """Exact algebraic identities and binning edge cases for Murphy decomposition."""

    def test_exact_identity_on_discrete_forecasts_and_exact_strategy(self) -> None:
        rng = np.random.default_rng(12345)
        grid = np.array([0.05, 0.25, 0.50, 0.75, 0.95], dtype=np.float64)
        p = rng.choice(grid, size=400)
        y = rng.binomial(1, np.clip(0.85 * p + 0.075, 0.01, 0.99)).astype(np.float64)

        decomp_exact = murphy_decomposition(y, p, strategy="exact")
        assert isinstance(decomp_exact, MurphyDecomposition)
        assert decomp_exact.strategy == "exact"
        assert decomp_exact.n_obs == 400
        assert decomp_exact.n_non_empty_bins == 5
        assert decomp_exact.within_bin_residual == 0.0
        assert 0.0 <= decomp_exact.uncertainty <= 0.25
        assert decomp_exact.reliability >= 0.0
        assert decomp_exact.resolution >= 0.0
        assert abs(decomp_exact.brier_score - decomp_exact.brier_binned) < 1e-12
        assert (
            abs(
                decomp_exact.brier_score
                - (decomp_exact.reliability - decomp_exact.resolution + decomp_exact.uncertainty)
            )
            < 1e-12
        )

        # Discrete forecasts that fall in constant-value uniform bins also have WBR == 0
        decomp_unif = murphy_decomposition(y, p, n_bins=10, strategy="uniform")
        assert abs(decomp_unif.within_bin_residual) < 1e-15
        assert abs(decomp_unif.brier_score - decomp_unif.brier_binned) < 1e-12
        assert decomp_unif.reliability == pytest.approx(decomp_exact.reliability, abs=1e-12)
        assert decomp_unif.resolution == pytest.approx(decomp_exact.resolution, abs=1e-12)

    @pytest.mark.parametrize("strategy", ["uniform", "quantile"])
    @pytest.mark.parametrize("n_bins", [1, 5, 10, 20])
    def test_extended_identity_with_wbr_on_continuous_forecasts(
        self,
        strategy: Any,
        n_bins: int,
    ) -> None:
        rng = np.random.default_rng(2026)
        p = rng.uniform(0.0, 1.0, size=600)
        # Include exact boundaries 0.0 and 1.0 explicitly
        p[0] = 0.0
        p[-1] = 1.0
        true_prob = np.clip(0.1 + 0.8 * p, 0.0, 1.0)
        y = rng.binomial(1, true_prob).astype(np.float64)

        decomp = murphy_decomposition(y, p, n_bins=n_bins, strategy=strategy)
        reconstructed = (
            decomp.reliability - decomp.resolution + decomp.uncertainty + decomp.within_bin_residual
        )

        assert decomp.strategy == strategy
        assert decomp.n_obs == 600
        assert 1 <= decomp.n_non_empty_bins <= n_bins
        assert 0.0 <= decomp.uncertainty <= 0.25
        assert decomp.reliability >= 0.0
        assert decomp.resolution >= 0.0
        assert abs(decomp.brier_score - reconstructed) < 1e-12
        assert abs(decomp.within_bin_residual - (decomp.brier_score - decomp.brier_binned)) < 1e-12
        # For continuous forecasts with n_bins == 1, WBR is strictly non-zero
        if n_bins == 1:
            assert abs(decomp.within_bin_residual) > 1e-4

    def test_quantile_binning_handles_heavy_ties_and_constant_forecasts(self) -> None:
        # 50% tied at 0.50
        p = np.array([0.1, 0.2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.8, 0.9], dtype=np.float64)
        y = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 1], dtype=np.float64)
        decomp = murphy_decomposition(y, p, n_bins=10, strategy="quantile")
        reconstructed = (
            decomp.reliability - decomp.resolution + decomp.uncertainty + decomp.within_bin_residual
        )
        assert abs(decomp.brier_score - reconstructed) < 1e-12
        assert decomp.n_non_empty_bins >= 1

        # All identical forecasts -> 1 bin
        p_const = np.full(10, 0.5, dtype=np.float64)
        decomp_const = murphy_decomposition(y, p_const, n_bins=10, strategy="quantile")
        assert decomp_const.n_non_empty_bins == 1
        assert abs(decomp_const.within_bin_residual) < 1e-15
        assert abs(decomp_const.brier_score - decomp_const.brier_binned) < 1e-12

    def test_invalid_strategy_and_n_bins_raise_value_error(self) -> None:
        y = [0, 1, 0, 1]
        p = [0.2, 0.8, 0.3, 0.7]
        with pytest.raises(ValueError, match="strategy"):
            murphy_decomposition(y, p, strategy="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n_bins"):
            murphy_decomposition(y, p, n_bins=0, strategy="uniform")
        with pytest.raises(ValueError, match="n_bins"):
            murphy_decomposition(y, p, n_bins=True, strategy="uniform")
