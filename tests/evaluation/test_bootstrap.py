"""Offline mathematical tests for event-level cluster-bootstrap and evaluate_calibration."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

import pm_quant.evaluation as evaluation_pkg
from pm_quant.evaluation import (
    BootstrapCI,
    CalibrationSummary,
    brier_score,
    cluster_bootstrap_diff,
    cluster_bootstrap_metric,
    evaluate_calibration,
    expected_calibration_error,
    log_loss,
    resolve_cluster_ids,
)


def _make_clustered_sample(
    *,
    n_clusters: int = 30,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build a synthetic multi-market-per-event sample with varying cluster sizes."""
    rng = np.random.default_rng(seed)
    y_list: list[float] = []
    p_list: list[float] = []
    cids: list[str] = []
    for g in range(n_clusters):
        size = 1 + (g % 4)  # cluster sizes 1, 2, 3, 4
        # Shared event-level latent probability shock
        event_shift = float(rng.normal(0.0, 0.12))
        for _ in range(size):
            p_i = float(rng.uniform(0.08, 0.92))
            p_true = float(np.clip(p_i + event_shift, 0.02, 0.98))
            y_i = float(rng.binomial(1, p_true))
            y_list.append(y_i)
            p_list.append(p_i)
            cids.append(f"EVT-{g:03d}")
    return np.asarray(y_list, dtype=np.float64), np.asarray(p_list, dtype=np.float64), cids


class TestResolveClusterIds:
    """Defensive handling of event_id=None/blank so independent markets never collapse."""

    def test_none_and_blank_event_ids_become_distinct_singletons(self) -> None:
        # With market_ids & venues
        resolved = resolve_cluster_ids(
            [None, "", "   ", "evt-1", " evt-1 "],
            market_ids=["m1", "m2", "m3", "m4", "m5"],
            venues=["polymarket", "polymarket", "kalshi", "kalshi", "kalshi"],
        )
        assert resolved == (
            "singleton:polymarket:m1",
            "singleton:polymarket:m2",
            "singleton:kalshi:m3",
            "kalshi:evt-1",
            "kalshi:evt-1",
        )
        assert len(set(resolved[:3])) == 3

        # Two markets with event_id=None -> n_clusters == 2 (never 1)
        two_none = resolve_cluster_ids([None, None], market_ids=["mkt_a", "mkt_b"])
        assert two_none == ("singleton:unknown:mkt_a", "singleton:unknown:mkt_b")
        assert len(set(two_none)) == 2

        # Without venues, non-empty event_ids remain unprefixed
        unprefixed = resolve_cluster_ids([None, "evt-1", " evt-1 "])
        assert unprefixed == ("singleton_row:0", "evt-1", "evt-1")

        # Fallback without market_ids -> singleton_row:{idx}
        row_fallback = resolve_cluster_ids([None, None])
        assert row_fallback == ("singleton_row:0", "singleton_row:1")
        assert len(set(row_fallback)) == 2

    def test_cross_venue_identical_event_ids_remain_distinct_clusters(self) -> None:
        resolved = resolve_cluster_ids(
            ["100", "100", "100"],
            market_ids=["m1", "m2", "m3"],
            venues=["polymarket", "kalshi", None],
        )
        assert resolved == ("polymarket:100", "kalshi:100", "unknown:100")
        assert len(set(resolved)) == 3

    def test_accepts_polars_series_with_nulls_and_numpy_object_arrays(self) -> None:
        ev = pl.Series("event_id", [None, "E1", None, "E1"], dtype=pl.String)
        mk = pl.Series("market_id", ["m1", "m2", "m3", "m4"], dtype=pl.String)
        vn = pl.Series("venue", ["kalshi", "kalshi", "kalshi", "kalshi"], dtype=pl.String)
        resolved = resolve_cluster_ids(ev, market_ids=mk, venues=vn)
        assert resolved == ("singleton:kalshi:m1", "kalshi:E1", "singleton:kalshi:m3", "kalshi:E1")
        assert len(set(resolved)) == 3

        arr_nan = np.array([float("nan"), "E2", None], dtype=object)
        resolved_arr = resolve_cluster_ids(arr_nan)
        assert resolved_arr == ("singleton_row:0", "E2", "singleton_row:2")

    def test_rejects_invalid_cluster_id_inputs(self) -> None:
        with pytest.raises(ValueError, match="1D sequence"):
            resolve_cluster_ids("evt-1")
        with pytest.raises(ValueError, match="non-empty"):
            resolve_cluster_ids([])
        with pytest.raises(ValueError, match="1-dimensional"):
            resolve_cluster_ids(np.array([["a", "b"]]))
        with pytest.raises(ValueError, match="market_ids length"):
            resolve_cluster_ids(["e1", "e2"], market_ids=["m1"])
        with pytest.raises(ValueError, match="venues length"):
            resolve_cluster_ids(["e1", "e2"], venues=["polymarket"])
        with pytest.raises(ValueError, match="1D Sequence"):
            resolve_cluster_ids(123)  # type: ignore[arg-type]


class TestClusterBootstrapInvariances:
    """Core statistical invariances required for valid cluster-bootstrap inference."""

    def test_permutation_invariance_is_exact(self) -> None:
        y, p, cids = _make_clustered_sample(n_clusters=25, seed=99)
        rng = np.random.default_rng(2026)
        perm = rng.permutation(len(y))
        y_perm = y[perm]
        p_perm = p[perm]
        cids_perm = [cids[int(i)] for i in perm]

        for metric_fn in (
            brier_score,
            log_loss,
            lambda yb, pb: expected_calibration_error(yb, pb, n_bins=5, strategy="uniform"),
        ):
            ci_orig = cluster_bootstrap_metric(y, p, cids, metric_fn, n_resamples=300, seed=42)
            ci_perm = cluster_bootstrap_metric(
                y_perm, p_perm, cids_perm, metric_fn, n_resamples=300, seed=42
            )
            assert abs(ci_orig.estimate - ci_perm.estimate) < 1e-12
            assert abs(ci_orig.bootstrap_mean - ci_perm.bootstrap_mean) < 1e-12
            assert abs(ci_orig.std_error - ci_perm.std_error) < 1e-12
            assert abs(ci_orig.ci_low - ci_perm.ci_low) < 1e-12
            assert abs(ci_orig.ci_high - ci_perm.ci_high) < 1e-12

        # Paired diff is also permutation-invariant
        p_ref = np.clip(0.5 * p + 0.25, 0.01, 0.99)
        p_ref_perm = p_ref[perm]
        diff_orig = cluster_bootstrap_diff(y, p, p_ref, cids, brier_score, n_resamples=300, seed=42)
        diff_perm = cluster_bootstrap_diff(
            y_perm, p_perm, p_ref_perm, cids_perm, brier_score, n_resamples=300, seed=42
        )
        assert abs(diff_orig.estimate - diff_perm.estimate) < 1e-12
        assert abs(diff_orig.std_error - diff_perm.std_error) < 1e-12
        assert abs(diff_orig.ci_low - diff_perm.ci_low) < 1e-12
        assert abs(diff_orig.ci_high - diff_perm.ci_high) < 1e-12

    def test_permutation_invariance_with_none_and_blank_cluster_ids(self) -> None:
        y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        p = np.array([0.12, 0.88, 0.35, 0.65, 0.52, 0.22, 0.77], dtype=np.float64)
        p_ref = np.array([0.50, 0.50, 0.40, 0.60, 0.50, 0.30, 0.70], dtype=np.float64)
        cids: list[str | None] = [None, "", "E1", "E1", "   ", None, "E2"]

        perm = [5, 2, 0, 6, 4, 3, 1]
        y_perm = y[perm]
        p_perm = p[perm]
        p_ref_perm = p_ref[perm]
        cids_perm = [cids[i] for i in perm]

        ci_orig = cluster_bootstrap_metric(y, p, cids, brier_score, n_resamples=250, seed=42)
        ci_perm = cluster_bootstrap_metric(
            y_perm, p_perm, cids_perm, brier_score, n_resamples=250, seed=42
        )
        assert ci_orig == ci_perm
        assert ci_orig.n_clusters == 6

        diff_orig = cluster_bootstrap_diff(y, p, p_ref, cids, brier_score, n_resamples=250, seed=42)
        diff_perm = cluster_bootstrap_diff(
            y_perm, p_perm, p_ref_perm, cids_perm, brier_score, n_resamples=250, seed=42
        )
        assert diff_orig == diff_perm

        sum_orig = evaluate_calibration(y, p, cids, n_bins=5, n_resamples=150, seed=42)
        sum_perm = evaluate_calibration(
            y_perm, p_perm, cids_perm, n_bins=5, n_resamples=150, seed=42
        )
        assert sum_orig.brier == sum_perm.brier
        assert sum_orig.log_loss == sum_perm.log_loss
        assert sum_orig.ece_uniform == sum_perm.ece_uniform
        assert sum_orig.ece_quantile == sum_perm.ece_quantile

    def test_intra_cluster_replication_invariance_vs_iid_underestimation(self) -> None:
        """Duplicating every row m=10x inside its cluster must leave clustered SE/CI identical,
        whereas treating the 10*G rows as independent singletons shrinks SE by ~sqrt(10).
        """
        rng = np.random.default_rng(31415)
        n_clusters = 40
        p1 = rng.uniform(0.1, 0.9, size=n_clusters)
        y1 = rng.binomial(1, np.clip(0.2 + 0.6 * p1, 0.05, 0.95)).astype(np.float64)
        cids1 = [f"event_{g:03d}" for g in range(n_clusters)]

        m = 10
        y10 = np.repeat(y1, m)
        p10 = np.repeat(p1, m)
        cids10_clustered = [cid for cid in cids1 for _ in range(m)]
        cids10_iid = [f"row_{idx:04d}" for idx in range(n_clusters * m)]

        for metric_fn in (
            brier_score,
            log_loss,
            lambda yb, pb: expected_calibration_error(yb, pb, n_bins=5, strategy="uniform"),
        ):
            ci_m1 = cluster_bootstrap_metric(y1, p1, cids1, metric_fn, n_resamples=1000, seed=42)
            ci_m10_clustered = cluster_bootstrap_metric(
                y10, p10, cids10_clustered, metric_fn, n_resamples=1000, seed=42
            )
            assert ci_m10_clustered.n_obs == n_clusters * m
            assert ci_m10_clustered.n_clusters == n_clusters
            assert abs(ci_m1.estimate - ci_m10_clustered.estimate) < 1e-12
            assert abs(ci_m1.bootstrap_mean - ci_m10_clustered.bootstrap_mean) < 1e-12
            assert abs(ci_m1.std_error - ci_m10_clustered.std_error) < 1e-12
            assert abs(ci_m1.ci_low - ci_m10_clustered.ci_low) < 1e-12
            assert abs(ci_m1.ci_high - ci_m10_clustered.ci_high) < 1e-12

        # Explicit anti-i.i.d. check: naive i.i.d. bootstrap shrinks SE by ~sqrt(10)
        ci_m1_brier = cluster_bootstrap_metric(
            y1, p1, cids1, brier_score, n_resamples=1500, seed=42
        )
        ci_m10_iid = cluster_bootstrap_metric(
            y10, p10, cids10_iid, brier_score, n_resamples=1500, seed=42
        )
        se_ratio = ci_m1_brier.std_error / ci_m10_iid.std_error
        assert 0.85 * math.sqrt(m) < se_ratio < 1.15 * math.sqrt(m)

    def test_reduction_to_iid_row_bootstrap_when_all_clusters_are_singletons(self) -> None:
        rng_data = np.random.default_rng(7)
        n = 50
        p = rng_data.uniform(0.05, 0.95, size=n)
        y = rng_data.binomial(1, p).astype(np.float64)
        # Lexicographically sorted singleton IDs match row index order 0..n-1
        cids = [f"s_{i:03d}" for i in range(n)]

        ci = cluster_bootstrap_metric(y, p, cids, brier_score, n_resamples=400, seed=99)

        # Manual row-by-row i.i.d. bootstrap with identical seed
        rng_boot = np.random.default_rng(99)
        draws = rng_boot.integers(0, n, size=(400, n))
        reps = np.array([brier_score(y[d], p[d]) for d in draws], dtype=np.float64)
        assert ci.estimate == pytest.approx(brier_score(y, p), abs=1e-12)
        assert ci.bootstrap_mean == pytest.approx(float(np.mean(reps)), abs=1e-12)
        assert ci.std_error == pytest.approx(float(np.std(reps, ddof=1)), abs=1e-12)
        q_lo, q_hi = np.quantile(reps, [0.025, 0.975])
        assert ci.ci_low == pytest.approx(float(q_lo), abs=1e-12)
        assert ci.ci_high == pytest.approx(float(q_hi), abs=1e-12)

    def test_none_event_ids_passed_directly_do_not_collapse(self) -> None:
        ci = cluster_bootstrap_metric(
            [0, 1],
            [0.2, 0.8],
            [None, None],
            brier_score,
            n_resamples=100,
            seed=42,
        )
        assert ci.n_clusters == 2
        assert ci.n_obs == 2


class TestPairedBootstrapDiffAndFacade:
    """Paired cluster-bootstrap diffs, validation guards, and evaluate_calibration() facade."""

    def test_paired_diff_identical_models_is_exactly_zero(self) -> None:
        y, p, cids = _make_clustered_sample(n_clusters=20, seed=11)
        diff = cluster_bootstrap_diff(y, p, p, cids, brier_score, n_resamples=200, seed=42)
        assert isinstance(diff, BootstrapCI)
        assert diff.estimate == 0.0
        assert diff.bootstrap_mean == 0.0
        assert diff.std_error == 0.0
        assert diff.ci_low == 0.0
        assert diff.ci_high == 0.0

        # Singleton fast path for paired diff as well
        cids_single = [f"m_{i:03d}" for i in range(len(y))]
        diff_single = cluster_bootstrap_diff(
            y, p, p, cids_single, log_loss, n_resamples=200, seed=42
        )
        assert diff_single.estimate == 0.0
        assert diff_single.std_error == 0.0
        assert diff_single.ci_low == 0.0
        assert diff_single.ci_high == 0.0

    def test_paired_diff_detects_strictly_better_model(self) -> None:
        rng = np.random.default_rng(555)
        n = 120
        p_good = rng.uniform(0.1, 0.9, size=n)
        y = rng.binomial(1, p_good).astype(np.float64)
        p_bad = np.full(n, 0.5, dtype=np.float64)
        cids = [f"evt_{i // 3:03d}" for i in range(n)]

        diff = cluster_bootstrap_diff(y, p_good, p_bad, cids, brier_score, n_resamples=500, seed=42)
        assert diff.estimate < 0.0
        assert diff.ci_high < 0.0

    def test_determinism_and_error_validation(self) -> None:
        y, p, cids = _make_clustered_sample(n_clusters=15, seed=7)
        ci_a = cluster_bootstrap_metric(y, p, cids, brier_score, n_resamples=200, seed=101)
        ci_b = cluster_bootstrap_metric(y, p, cids, brier_score, n_resamples=200, seed=101)
        assert ci_a == ci_b

        # < 2 unique clusters -> ValueError
        with pytest.raises(ValueError, match="at least 2 unique clusters"):
            cluster_bootstrap_metric([0, 1, 0], [0.2, 0.8, 0.3], ["E1", "E1", "E1"], brier_score)
        with pytest.raises(ValueError, match="at least 2 unique clusters"):
            cluster_bootstrap_diff([0, 1], [0.2, 0.8], [0.5, 0.5], ["E1", "E1"], brier_score)

        # Invalid hyperparameters and lengths
        with pytest.raises(ValueError, match="n_resamples"):
            cluster_bootstrap_metric(y, p, cids, brier_score, n_resamples=1)
        with pytest.raises(ValueError, match="confidence_level"):
            cluster_bootstrap_metric(y, p, cids, brier_score, confidence_level=1.0)
        with pytest.raises(ValueError, match="confidence_level"):
            cluster_bootstrap_metric(y, p, cids, brier_score, confidence_level=True)
        with pytest.raises(ValueError, match="seed"):
            cluster_bootstrap_metric(y, p, cids, brier_score, seed=True)
        with pytest.raises(ValueError, match="cluster_ids length"):
            cluster_bootstrap_metric([0, 1], [0.2, 0.8], ["e1"], brier_score)
        with pytest.raises(ValueError, match="cluster_ids length"):
            cluster_bootstrap_diff([0, 1], [0.2, 0.8], [0.5, 0.5], ["e1"], brier_score)
        with pytest.raises(ValueError, match="cluster_ids length"):
            evaluate_calibration([0, 1], [0.2, 0.8], ["e1"])

        # Non-finite metric_fn output rejected
        with pytest.raises(ValueError, match="non-finite point estimate"):
            cluster_bootstrap_metric([0, 1], [0.2, 0.8], ["e1", "e2"], lambda _y, _p: float("nan"))

        calls = {"n": 0}

        def _nan_on_boot(_y: np.ndarray, _p: np.ndarray) -> float:
            calls["n"] += 1
            return 0.1 if calls["n"] == 1 else float("inf")

        with pytest.raises(ValueError, match="non-finite value during bootstrap"):
            cluster_bootstrap_metric([0, 1], [0.2, 0.8], ["e1", "e2"], _nan_on_boot, n_resamples=5)

    def test_evaluate_calibration_facade_and_public_exports(self) -> None:
        y, p, cids = _make_clustered_sample(n_clusters=30, seed=42)
        summary = evaluate_calibration(
            y,
            p,
            cids,
            n_bins=10,
            n_resamples=250,
            confidence_level=0.95,
            seed=42,
        )
        assert isinstance(summary, CalibrationSummary)
        assert summary.n_obs == len(y)
        assert summary.n_clusters == 30
        assert summary.brier.estimate == pytest.approx(
            summary.murphy_uniform.brier_score, abs=1e-12
        )
        assert summary.ece_uniform.estimate == pytest.approx(
            summary.reliability_uniform.ece, abs=1e-12
        )
        assert summary.ece_quantile.estimate == pytest.approx(
            summary.reliability_quantile.ece, abs=1e-12
        )
        assert summary.brier.ci_low <= summary.brier.estimate <= summary.brier.ci_high
        assert summary.log_loss.ci_low <= summary.log_loss.estimate <= summary.log_loss.ci_high
        assert summary.spiegelhalter.n_obs == len(y)

        # Public package __all__ sanity check
        for symbol in (
            "brier_score",
            "log_loss",
            "kl_kelly_bridge",
            "reliability_curve",
            "spiegelhalter_z_test",
            "resolve_cluster_ids",
            "cluster_bootstrap_metric",
            "cluster_bootstrap_diff",
            "evaluate_calibration",
        ):
            assert hasattr(evaluation_pkg, symbol)
