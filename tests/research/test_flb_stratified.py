"""Offline unit tests for research/02_flb_stratified.py."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.special import expit, logit  # type: ignore[import-untyped]

from pm_quant.evaluation import count_dsr_trials
from pm_quant.ingest.historical_schema import (
    HistoricalSnapshotRecord,
    write_historical_parquet,
)
from pm_quant.ingest.schemas import Venue

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SCRIPT_PATH = _REPO_ROOT / "research" / "02_flb_stratified.py"
_SPEC = importlib.util.spec_from_file_location("research_02_flb_stratified", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules["research_02_flb_stratified"] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _simulate_logit_dgp(
    *,
    n_obs: int,
    n_clusters: int,
    alpha_true: float,
    beta_true: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, size=n_obs)
    x = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    p_star = expit(alpha_true + beta_true * x)
    y = rng.binomial(1, p_star).astype(np.float64)
    cluster_ids = [f"evt_{idx % n_clusters:04d}" for idx in range(n_obs)]
    return y, p, cluster_ids


def _make_record(
    *,
    venue: Venue,
    market_id: str,
    event_id: str | None,
    category: str | None,
    fee_type: str | None = None,
    is_yes_no: bool = True,
    neg_risk: bool | None = None,
    tau_hours: float = 48.0,
    p_mkt: float = 0.55,
    vol_usd_le_t: float = 2500.0,
    outcome_y: Any = 1,
    trades_truncated: bool = False,
) -> HistoricalSnapshotRecord:
    end_ts = datetime(2026, 10, 15, 12, 0, 0, tzinfo=UTC)
    snap_ts = end_ts - timedelta(hours=tau_hours)
    tau_dec = Decimal(f"{tau_hours / 24.0:.6f}")
    return HistoricalSnapshotRecord(
        venue=venue,
        market_id=market_id,
        token_id=f"tok_{market_id}" if venue == "polymarket" else None,
        event_id=event_id,
        title=f"Synthetic {market_id}",
        category=category,
        outcome_side="yes" if is_yes_no else "outcome_0",
        outcome_label="Yes" if is_yes_no else "Team A",
        is_yes_no=is_yes_no,
        neg_risk=neg_risk,
        open_time_utc=snap_ts - timedelta(days=5),
        snapshot_ts_utc=snap_ts,
        end_time_utc=end_ts,
        tau_days=tau_dec,
        log1p_tau=math.log1p(float(tau_dec)),
        p_mkt=Decimal(f"{p_mkt:.6f}"),
        vol_usd_le_t=Decimal(f"{vol_usd_le_t:.2f}"),
        vol_contracts_le_t=Decimal("5000.00") if venue == "kalshi" else None,
        vol_unit="usd" if venue == "polymarket" else "contracts_notional",
        trade_count_le_t=25,
        trades_truncated=trades_truncated,
        price_source="candlestick" if venue == "kalshi" else "clob_midpoint",
        outcome_y=outcome_y,
        fee_type=fee_type,
        hist_yes_bid=Decimal(f"{max(0.01, p_mkt - 0.01):.6f}"),
        hist_yes_ask=Decimal(f"{min(0.99, p_mkt + 0.01):.6f}"),
    )


def _write_synthetic_venue_parquet(
    data_dir: Path,
    *,
    venue: Venue,
    seed: int,
) -> Path:
    rng = np.random.default_rng(seed)
    records: list[HistoricalSnapshotRecord] = []
    tau_choices = [6.0, 36.0, 120.0, 240.0, 900.0]

    if venue == "polymarket":
        # 50 politics, 25 sports, 6 culture, 4 tech -> culture+tech (N<=10) pool to other_categories
        categories = ["politics"] * 50 + ["sports"] * 25 + ["culture"] * 6 + ["tech"] * 4
    else:
        # 35 sports, 25 economics, 20 weather, 5 finance
        categories = ["KXNFLGAME"] * 35 + ["KXCPI"] * 25 + ["KXHIGHNY"] * 20 + ["KXINX"] * 5

    n_total = len(categories)
    # Cover all 4 probability zones + [0.60, 0.90) well
    p_grid = np.linspace(0.05, 0.95, n_total)
    rng.shuffle(p_grid)

    for idx, raw_cat in enumerate(categories):
        p_val = float(p_grid[idx])
        # Inject mild negative bias on Kalshi economics in [0.60, 0.90)
        p_true = p_val
        if venue == "kalshi" and raw_cat == "KXCPI" and 0.60 <= p_val < 0.90:
            p_true = max(0.05, p_val - 0.25)
        y_val: Any = int(rng.binomial(1, p_true))
        tau_h = tau_choices[idx % len(tau_choices)]
        vol_val = float(1200.0 + (idx + 1) * 400.0)
        is_yn = not (venue == "polymarket" and idx < 2)
        neg_risk = (idx % 3 != 0) if venue == "polymarket" else None
        truncated = venue == "polymarket" and (idx % 5 == 0)
        event_id = None if idx % 11 == 0 else f"{venue}_evt_{idx // 2:03d}"

        records.append(
            _make_record(
                venue=venue,
                market_id=f"{venue}_mkt_{idx:03d}",
                event_id=event_id,
                category=raw_cat,
                fee_type=None,
                is_yes_no=is_yn,
                neg_risk=neg_risk,
                tau_hours=tau_h,
                p_mkt=p_val,
                vol_usd_le_t=vol_val,
                outcome_y=y_val,
                trades_truncated=truncated,
            )
        )

    out_path = data_dir / f"{venue}_v1.parquet"
    return write_historical_parquet(records, out_path)


class TestExploratoryLogitFLB:
    """Offline statistical recovery and edge-case tests for fit_exploratory_logit_flb."""

    def test_calibrated_synthetic_recovers_alpha_zero_beta_one(self) -> None:
        y, p, clusters = _simulate_logit_dgp(
            n_obs=800,
            n_clusters=400,
            alpha_true=0.0,
            beta_true=1.0,
            seed=101,
        )
        res = _MODULE.fit_exploratory_logit_flb(y, p, clusters)
        assert res is not None
        assert res["exploratory_in_sample"] is True
        assert res["converged"] is True
        assert res["separation_detected"] is False
        assert abs(res["alpha"]) < 0.25
        assert abs(res["beta"] - 1.0) < 0.20
        assert res["p_alpha_eq_0"] > 0.05
        assert res["p_beta_eq_1"] > 0.05
        assert res["alpha_ci95"][0] < res["alpha"] < res["alpha_ci95"][1]
        assert res["beta_ci95"][0] < res["beta"] < res["beta_ci95"][1]

    def test_classic_flb_synthetic_detects_slope_above_one(self) -> None:
        y, p, clusters = _simulate_logit_dgp(
            n_obs=800,
            n_clusters=400,
            alpha_true=0.0,
            beta_true=1.6,
            seed=202,
        )
        res = _MODULE.fit_exploratory_logit_flb(y, p, clusters)
        assert res is not None
        assert res["exploratory_in_sample"] is True
        assert res["beta"] > 1.2
        assert res["wald_z_beta_eq_1"] > 0.0
        assert res["p_beta_eq_1"] < 0.01
        assert abs(res["alpha"]) < 0.30

    def test_yes_bias_synthetic_detects_negative_intercept(self) -> None:
        y, p, clusters = _simulate_logit_dgp(
            n_obs=800,
            n_clusters=400,
            alpha_true=-0.7,
            beta_true=1.0,
            seed=303,
        )
        res = _MODULE.fit_exploratory_logit_flb(y, p, clusters)
        assert res is not None
        assert res["exploratory_in_sample"] is True
        assert res["alpha"] < -0.3
        assert res["p_alpha_eq_0"] < 0.01
        assert res["p_beta_eq_1"] > 0.05

    def test_perfect_separation_is_handled_cleanly(self) -> None:
        p = np.linspace(0.05, 0.95, 40)
        y = (p > 0.5).astype(np.float64)
        clusters = [f"evt_{i}" for i in range(40)]

        res = _MODULE.fit_exploratory_logit_flb(y, p, clusters)
        assert res is not None
        assert res["exploratory_in_sample"] is True
        assert res["converged"] is False
        assert res["separation_detected"] is True
        assert res["alpha"] is None
        assert res["beta"] is None
        assert res["p_beta_eq_1"] is None
        assert isinstance(res["note"], str) and "separation" in res["note"].lower()

    def test_preconditions_return_none_when_clusters_lt_20_or_constant_y(self) -> None:
        y, p, _ = _simulate_logit_dgp(
            n_obs=40,
            n_clusters=15,
            alpha_true=0.0,
            beta_true=1.0,
            seed=404,
        )
        few_clusters = [f"evt_{i % 15}" for i in range(40)]
        assert _MODULE.fit_exploratory_logit_flb(y, p, few_clusters) is None

        all_zeros = np.zeros(30, dtype=np.float64)
        p_30 = np.linspace(0.1, 0.9, 30)
        clusters_30 = [f"evt_{i}" for i in range(30)]
        assert _MODULE.fit_exploratory_logit_flb(all_zeros, p_30, clusters_30) is None
        assert _MODULE.fit_exploratory_logit_flb(np.ones(30), p_30, clusters_30) is None


class TestEvaluateStratum:
    """Tests for evaluate_stratum power gating, binning rule, and metrics."""

    def test_insufficient_stratum_suppresses_ci_pvalue_and_glm(self) -> None:
        df = pl.DataFrame(
            {
                "venue": ["kalshi"] * 10,
                "market_id": [f"mkt_{i}" for i in range(10)],
                "event_id": [f"evt_{i // 2}" for i in range(10)],
                "p_mkt": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9],
                "outcome_y": [0, 0, 1, 0, 1, 1, 0, 1, 1, 1],
            }
        )
        res = _MODULE.evaluate_stratum(df, seed=42, n_resamples=200)

        assert res["N"] == 10
        assert res["G"] == 5
        assert res["cluster_ratio"] == pytest.approx(2.0)
        assert res["power_status"] == "insufficient"
        assert res["o_bar"] == pytest.approx(0.6)
        assert res["p_bar"] == pytest.approx(0.535)
        assert res["signed_bias"] == pytest.approx(0.065)

        assert res["n_bins"] is None
        assert res["signed_bias_ci95"] is None
        assert res["brier"] is None
        assert res["brier_skill_score"] is None
        assert res["log_loss"] is None
        assert res["ece_uniform"] is None
        assert res["ece_quantile"] is None
        assert res["spiegelhalter"] is None
        assert res["logit_flb"] is None
        assert res["note"] == "Suppressed: insufficient sample/clusters"

    def test_low_power_uses_5_bins_and_skips_glm_below_20_clusters(self) -> None:
        rng = np.random.default_rng(77)
        n_obs = 24
        p = rng.uniform(0.1, 0.9, size=n_obs)
        y = rng.binomial(1, p)
        df = pl.DataFrame(
            {
                "venue": ["kalshi"] * n_obs,
                "market_id": [f"mkt_{i}" for i in range(n_obs)],
                "event_id": [f"evt_{i % 15}" for i in range(n_obs)],
                "p_mkt": p,
                "outcome_y": y,
            }
        )
        res = _MODULE.evaluate_stratum(df, seed=42, n_resamples=200)

        assert res["N"] == 24
        assert res["G"] == 15
        assert res["power_status"] == "low_power"
        assert res["n_bins"] == 5
        assert res["signed_bias_ci95"] is not None
        assert res["brier"] is not None
        assert res["spiegelhalter"] is not None
        assert res["logit_flb"] is None  # G = 15 < 20

    def test_ok_large_stratum_uses_10_bins_and_fits_glm(self) -> None:
        y, p, clusters = _simulate_logit_dgp(
            n_obs=120,
            n_clusters=60,
            alpha_true=0.0,
            beta_true=1.0,
            seed=88,
        )
        df = pl.DataFrame(
            {
                "venue": ["polymarket"] * 120,
                "market_id": [f"pm_{i}" for i in range(120)],
                "event_id": clusters,
                "p_mkt": p,
                "outcome_y": y.astype(int),
            }
        )
        res = _MODULE.evaluate_stratum(df, seed=42, n_resamples=200)

        assert res["N"] == 120
        assert res["G"] == 60
        assert res["power_status"] == "ok"
        assert res["n_bins"] == 10
        assert res["signed_bias_ci95"] is not None
        assert res["brier_skill_score"] is not None
        assert res["logit_flb"] is not None
        assert res["logit_flb"]["exploratory_in_sample"] is True
        assert res["note"] is None


class TestCLIEndToEndAndExperimentsLogHygiene:
    """End-to-end offline CLI checks verifying JSON schema and untouched experiments_log.csv."""

    def test_cli_outputs_all_six_sections_and_never_touches_experiments_log(
        self,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "historical"
        _write_synthetic_venue_parquet(data_dir, venue="polymarket", seed=11)
        _write_synthetic_venue_parquet(data_dir, venue="kalshi", seed=22)
        out_path = tmp_path / "reports" / "02_flb_stratified.json"

        repo_log = _REPO_ROOT / "experiments_log.csv"
        log_before_bytes = repo_log.read_bytes()
        assert count_dsr_trials(repo_log) == 0

        rc = _MODULE.main(
            [
                "--data-dir",
                str(data_dir),
                "--seed",
                "42",
                "--n-resamples",
                "150",
                "--out",
                str(out_path),
            ]
        )
        assert rc == 0
        assert out_path.is_file()

        # Verify experiments_log.csv was never touched and DSR trial count remains 0
        assert repo_log.read_bytes() == log_before_bytes
        assert count_dsr_trials(repo_log) == 0

        payload = json.loads(out_path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == "eda_flb_stratified_v1"
        assert set(payload["venues"].keys()) == {"polymarket", "kalshi"}

        pm = payload["venues"]["polymarket"]
        ks = payload["venues"]["kalshi"]

        # (1) venue_overall + GLM + 4 probability zones + specular check
        for v_rep in (pm, ks):
            assert v_rep["venue_overall"]["logit_flb"] is not None
            zones = v_rep["probability_zones"]
            assert set(zones.keys()) == {"longshot_yes", "mid_low", "mid_high", "favorite_yes"}
            assert sum(z["N"] for z in zones.values()) == v_rep["venue_overall"]["N"]
            assert "gap_sum_longshot_plus_favorite" in v_rep["specular_flb_check"]

        # (2) by_category (with other_categories on Polymarket for N <= 10)
        assert "other_categories" in pm["by_category"]
        assert pm["by_category"]["other_categories"]["N"] == 10
        assert set(pm["by_category"]["other_categories"]["pooled_categories"]) == {
            "culture",
            "tech",
        }
        assert "sports" in ks["by_category"]
        assert "economics" in ks["by_category"]
        assert "weather" in ks["by_category"]

        # (3) by_volume_tier + Polymarket truncation sensitivity
        for v_rep in (pm, ks):
            assert {"low_vol", "mid_vol", "high_vol"}.issubset(v_rep["by_volume_tier"].keys())
        pm_sens = pm["by_volume_tier"]["sensitivity_excluding_truncated"]
        assert pm_sens["n_excluded"] > 0
        assert pm_sens["overall"]["N"] == pm["venue_overall"]["N"] - pm_sens["n_excluded"]

        # (4) by_contract_type
        assert set(pm["by_contract_type"]["is_yes_no_audit"].keys()) == {
            "yes_no",
            "symmetric_non_yes_no",
        }
        assert set(pm["by_contract_type"]["structural_subclass"].keys()) == {
            "neg_risk_bracket",
            "standalone_binary",
        }
        assert set(ks["by_contract_type"]["structural_subclass"].keys()) == {
            "sports_head_to_head",
            "threshold_or_bracket",
        }

        # (5) by_tau_bucket (<1d .. >30d + Kalshi >=7d)
        for bucket in ("<1d", "1-3d", "3-7d", "7-30d", ">30d"):
            assert bucket in pm["by_tau_bucket"]
            assert bucket in ks["by_tau_bucket"]
        assert ">=7d" in ks["by_tau_bucket"]
        assert ks["by_tau_bucket"][">=7d"]["N"] == (
            ks["by_tau_bucket"]["7-30d"]["N"] + ks["by_tau_bucket"][">30d"]["N"]
        )

        # (6) tail_driver_check on [0.60, 0.90)
        assert ks["tail_driver_check"]["interval"] == "[0.60, 0.90)"
        assert {"sports", "economics", "weather"}.issubset(
            ks["tail_driver_check"]["by_macro_category"].keys()
        )
        assert ks["tail_driver_check"]["primary_driver"] is not None

        assert pm["tail_driver_check"]["interval"] == "[0.60, 0.90)"
        assert set(pm["tail_driver_check"]["by_macro_category"].keys()) == {
            "politics",
            "non_politics",
        }


class TestSpecularCheckAndCategoryPoolingRegressions:
    """Regression tests for powered specular YES/NO bootstrap and N < 15 category pooling."""

    @pytest.mark.parametrize(
        ("y_longshot", "y_favorite", "expected_diag"),
        [
            # Calibrated tails: longshot ~ 0.10, favorite ~ 0.90 -> sum ~ 0
            ([1] * 3 + [0] * 27, [1] * 27 + [0] * 3, "consistent_with_yes_no_symmetry"),
            # YES-overpricing: both tails underperform p -> gap_sum < 0
            ([0] * 30, [1] * 15 + [0] * 15, "asymmetric_yes_overpricing"),
            # NO-overpricing: both tails outperform p -> gap_sum > 0
            ([1] * 15 + [0] * 15, [1] * 30, "asymmetric_no_overpricing"),
        ],
    )
    def test_specular_flb_check_bootstrap_diagnoses_all_regimes(
        self,
        y_longshot: list[int],
        y_favorite: list[int],
        expected_diag: str,
    ) -> None:
        n_tail = len(y_longshot)
        p_vals = [0.10] * n_tail + [0.90] * n_tail
        y_vals = y_longshot + y_favorite
        df = pl.DataFrame(
            {
                "venue": ["polymarket"] * (2 * n_tail),
                "market_id": [f"pm_{i:03d}" for i in range(2 * n_tail)],
                "event_id": [f"evt_{i % n_tail:03d}" for i in range(2 * n_tail)],
                "p_mkt": p_vals,
                "outcome_y": y_vals,
            }
        )
        zones: dict[str, dict[str, Any]] = {}
        for zname, low, high, inc_high, _ in _MODULE.PROBABILITY_ZONES:
            zdf = _MODULE._filter_probability_zone(df, low, high, include_high=inc_high)
            zones[zname] = _MODULE.evaluate_stratum(
                zdf, seed=42, n_resamples=200, include_glm=False
            )

        spec = _MODULE._compute_specular_flb_check(df, zones, seed=42, n_resamples=300)
        assert spec["symmetry_diagnosis"] == expected_diag
        assert spec["gap_sum_ci95"] is not None
        assert spec["gap_diff_ci95"] is not None
        assert spec["gap_sum_ci95"]["n_valid_resamples"] == 300
        assert (
            spec["gap_sum_ci95"]["ci_low"]
            <= spec["gap_sum_ci95"]["estimate"]
            <= spec["gap_sum_ci95"]["ci_high"]
        )

    def test_polymarket_category_with_n_between_11_and_14_pools_into_other_categories(
        self,
        tmp_path: Path,
    ) -> None:
        rng = np.random.default_rng(77)
        # 30 politics + 12 tech + 5 crypto -> tech (N=12 < 15) must pool with crypto (N=5)
        categories = ["politics"] * 30 + ["tech"] * 12 + ["crypto"] * 5
        records = [
            _make_record(
                venue="polymarket",
                market_id=f"pm_{idx:03d}",
                event_id=f"evt_{idx:03d}",
                category=cat,
                p_mkt=float(0.10 + 0.80 * (idx / len(categories))),
                outcome_y=int(rng.binomial(1, 0.5)),
                vol_usd_le_t=float(1500.0 + idx * 200.0),
            )
            for idx, cat in enumerate(categories)
        ]
        write_historical_parquet(records, tmp_path / "polymarket_v1.parquet")

        rep = _MODULE.analyze_single_venue("polymarket", tmp_path, seed=42, n_resamples=100)
        pooled = rep["by_category"]["other_categories"]
        assert pooled["N"] == 17
        assert pooled["pooled_categories"] == ["crypto", "tech"]
        assert pooled["pooling_rule"] == "canonical_category N < 15"
