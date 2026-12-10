"""Offline tests for experiments_log.csv schema, atomic appends, and DSR trial counts."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pm_quant.evaluation import (
    EXPERIMENTS_LOG_COLUMNS,
    VALID_EXPERIMENT_STAGES,
    VALID_EXPERIMENT_VENUES,
    ExperimentRecord,
    ExperimentStage,
    ExperimentVenue,
    append_experiment_record,
    append_experiment_records,
    canonicalize_params_json,
    count_dsr_trials,
    evaluate_calibration,
    experiment_record_from_summary,
    load_experiments_log,
    resolve_git_sha,
)


def _sample_record(
    *,
    experiment_id: str = "exp_001",
    stage: ExperimentStage = "baseline",
    venue: ExperimentVenue = "polymarket",
    sharpe_oos: float | None = None,
    spiegelhalter_z: float | None = 1.25,
    spiegelhalter_p: float | None = 0.2113,
    params_json: str = '{"seed": 42, "n_bins": 10}',
    notes: str = "initial run",
) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id=experiment_id,
        timestamp_utc=datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC),
        git_sha="abc1234",
        stage=stage,
        venue=venue,
        model_name="market_mid_raw",
        model_family="market_baseline",
        dataset_version="historical_v1",
        n_obs=320,
        n_clusters=240,
        brier_score=0.142,
        brier_ci_low=0.121,
        brier_ci_high=0.165,
        murphy_reliability=0.008,
        murphy_resolution=0.112,
        murphy_uncertainty=0.246,
        log_loss=0.445,
        log_loss_ci_low=0.390,
        log_loss_ci_high=0.501,
        ece_uniform=0.052,
        ece_quantile=0.049,
        spiegelhalter_z=spiegelhalter_z,
        spiegelhalter_p=spiegelhalter_p,
        sharpe_oos=sharpe_oos,
        params_json=params_json,
        notes=notes,
    )


class TestExperimentRecordValidation:
    """Strict schema and domain validation for ExperimentRecord."""

    def test_canonical_schema_has_exact_26_columns(self) -> None:
        assert len(EXPERIMENTS_LOG_COLUMNS) == 26
        assert len(set(EXPERIMENTS_LOG_COLUMNS)) == 26
        assert VALID_EXPERIMENT_STAGES == frozenset(
            {"baseline", "cv", "ablation", "final_fit", "backtest", "live"}
        )
        assert VALID_EXPERIMENT_VENUES == frozenset({"polymarket", "kalshi", "combined"})

    def test_params_json_normalized_sorted_keys(self) -> None:
        rec = _sample_record(params_json='{"z": 1, "a": [2, 3]}')
        assert rec.params_json == '{"a": [2, 3], "z": 1}'
        assert canonicalize_params_json(None) == "{}"
        assert canonicalize_params_json({"b": 2, "a": 1}) == '{"a": 1, "b": 2}'

    @pytest.mark.parametrize(
        ("overrides", "pattern"),
        [
            ({"experiment_id": "   "}, "experiment_id"),
            ({"git_sha": ""}, "git_sha"),
            ({"model_name": ""}, "model_name"),
            ({"model_family": " "}, "model_family"),
            ({"dataset_version": ""}, "dataset_version"),
            ({"timestamp_utc": datetime(2026, 12, 14, 10, 0, 0)}, "timezone-aware"),
            ({"stage": "prod"}, "stage"),
            ({"venue": "metaculus"}, "venue"),
            ({"n_obs": 0}, "n_obs"),
            ({"n_obs": True}, "n_obs"),
            ({"n_clusters": 0}, "n_clusters"),
            ({"n_obs": 10, "n_clusters": 11}, "cannot exceed n_obs"),
            ({"brier_score": 1.05}, "brier_score"),
            ({"brier_score": float("nan")}, "brier_score"),
            ({"brier_ci_low": 0.20, "brier_ci_high": 0.15}, "brier_ci_low"),
            ({"murphy_reliability": -0.01}, "murphy_reliability"),
            ({"murphy_uncertainty": 0.30}, "murphy_uncertainty"),
            ({"log_loss": -0.1}, "log_loss"),
            ({"log_loss_ci_low": 0.6, "log_loss_ci_high": 0.5}, "log_loss_ci_low"),
            ({"ece_uniform": 1.2}, "ece_uniform"),
            ({"ece_quantile": -0.01}, "ece_quantile"),
            ({"spiegelhalter_z": float("inf")}, "spiegelhalter_z"),
            ({"spiegelhalter_p": 1.01}, "spiegelhalter_p"),
            ({"sharpe_oos": float("nan")}, "sharpe_oos"),
            ({"params_json": "{not valid json"}, "not valid JSON"),
            ({"params_json": ""}, "valid JSON"),
            ({"params_json": '{"x": NaN}'}, "non-RFC-8259"),
            ({"notes": 123}, "notes"),
        ],
    )
    def test_invalid_record_fields_raise_value_error(
        self,
        overrides: dict[str, Any],
        pattern: str,
    ) -> None:
        base_kwargs: dict[str, Any] = {
            "experiment_id": "exp_valid",
            "timestamp_utc": datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC),
            "git_sha": "abc1234",
            "stage": "cv",
            "venue": "kalshi",
            "model_name": "platt_v1",
            "model_family": "frequentist",
            "dataset_version": "historical_v1",
            "n_obs": 100,
            "n_clusters": 50,
            "brier_score": 0.15,
            "brier_ci_low": 0.12,
            "brier_ci_high": 0.18,
            "murphy_reliability": 0.01,
            "murphy_resolution": 0.10,
            "murphy_uncertainty": 0.24,
            "log_loss": 0.48,
            "log_loss_ci_low": 0.42,
            "log_loss_ci_high": 0.54,
            "ece_uniform": 0.05,
            "ece_quantile": 0.05,
        }
        base_kwargs.update(overrides)
        with pytest.raises(ValueError, match=pattern):
            ExperimentRecord(**base_kwargs)


class TestExperimentsLogIOAndDSRCount:
    """Round-trip atomic CSV persistence, schema-drift guards, and DSR trial counting."""

    def test_round_trip_create_append_and_load_in_tmp_path(self, tmp_path: Path) -> None:
        log_path = tmp_path / "experiments_log.csv"
        rec1 = _sample_record(
            experiment_id="baseline_poly",
            stage="baseline",
            venue="polymarket",
            sharpe_oos=None,
            notes='raw p_mkt, "quoted" note',
        )
        rec2 = _sample_record(
            experiment_id="backtest_kelly_01",
            stage="backtest",
            venue="kalshi",
            spiegelhalter_z=None,
            spiegelhalter_p=None,
            sharpe_oos=1.42,
            params_json='{"kelly_frac": 0.25, "n_bins": 10}',
            notes="",
        )

        append_experiment_record(rec1, log_path)
        append_experiment_record(rec2, log_path)

        frame = load_experiments_log(log_path)
        assert tuple(frame.columns) == EXPERIMENTS_LOG_COLUMNS
        assert frame.height == 2
        assert frame["experiment_id"].to_list() == ["baseline_poly", "backtest_kelly_01"]
        assert frame["sharpe_oos"].to_list()[0] is None
        assert frame["sharpe_oos"].to_list()[1] == pytest.approx(1.42, abs=1e-12)
        assert frame["spiegelhalter_z"].to_list()[1] is None
        assert frame["notes"].to_list() == ['raw p_mkt, "quoted" note', ""]
        assert json.loads(frame["params_json"].to_list()[1]) == {"kelly_frac": 0.25, "n_bins": 10}

        # Ensure tests never dirty repo root experiments_log.csv
        repo_root_log = Path(__file__).resolve().parents[2] / "experiments_log.csv"
        assert log_path != repo_root_log

    def test_duplicate_experiment_id_blocked_by_default(self, tmp_path: Path) -> None:
        log_path = tmp_path / "experiments_log.csv"
        rec = _sample_record(experiment_id="unique_trial_1", stage="cv")
        append_experiment_record(rec, log_path)

        with pytest.raises(ValueError, match="Duplicate experiment_id"):
            append_experiment_record(rec, log_path, allow_duplicate_id=False)

        # Explicit opt-in allows appending duplicate ID
        append_experiment_record(rec, log_path, allow_duplicate_id=True)
        assert load_experiments_log(log_path).height == 2

    def test_append_experiment_records_atomic_rollback_on_duplicate(self, tmp_path: Path) -> None:
        log_path = tmp_path / "experiments_log.csv"
        rec_existing = _sample_record(experiment_id="existing_id", stage="baseline", venue="kalshi")
        rec_new = _sample_record(experiment_id="fresh_id", stage="baseline", venue="polymarket")
        append_experiment_record(rec_existing, log_path)

        # Duplicate against existing log on 2nd element -> neither record is appended
        with pytest.raises(ValueError, match="Duplicate experiment_id"):
            append_experiment_records([rec_new, rec_existing], log_path, allow_duplicate_id=False)
        assert load_experiments_log(log_path)["experiment_id"].to_list() == ["existing_id"]

        # Duplicate within incoming batch -> file remains untouched
        with pytest.raises(ValueError, match="Duplicate experiment_id"):
            append_experiment_records([rec_new, rec_new], log_path, allow_duplicate_id=False)
        assert load_experiments_log(log_path)["experiment_id"].to_list() == ["existing_id"]

        # Empty batch rejected
        with pytest.raises(ValueError, match="non-empty"):
            append_experiment_records([], log_path)

    def test_schema_drift_and_corrupted_header_rejected(self, tmp_path: Path) -> None:
        bad_header = tmp_path / "drift.csv"
        bad_header.write_text("experiment_id,brier_score\nfoo,0.1\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Schema drift"):
            append_experiment_record(_sample_record(), bad_header)
        with pytest.raises(ValueError, match="Schema drift"):
            load_experiments_log(bad_header)

        empty_file = tmp_path / "empty.csv"
        empty_file.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty or missing"):
            append_experiment_record(_sample_record(), empty_file)
        with pytest.raises(ValueError, match="empty or missing"):
            load_experiments_log(empty_file)

        malformed_row = tmp_path / "malformed.csv"
        malformed_row.write_text(
            ",".join(EXPERIMENTS_LOG_COLUMNS) + "\nonly_one_cell\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Malformed CSV row"):
            append_experiment_record(_sample_record(), malformed_row)

        with pytest.raises(FileNotFoundError):
            load_experiments_log(tmp_path / "missing.csv")

    def test_count_dsr_trials_excludes_baselines_and_filters_by_venue(self, tmp_path: Path) -> None:
        log_path = tmp_path / "experiments_log.csv"
        records = [
            _sample_record(experiment_id="base_poly", stage="baseline", venue="polymarket"),
            _sample_record(experiment_id="base_kalshi", stage="baseline", venue="kalshi"),
            _sample_record(experiment_id="cv_platt_poly", stage="cv", venue="polymarket"),
            _sample_record(experiment_id="ablation_tau_poly", stage="ablation", venue="polymarket"),
            _sample_record(experiment_id="cv_beta_kalshi", stage="cv", venue="kalshi"),
        ]
        for rec in records:
            append_experiment_record(rec, log_path)

        assert count_dsr_trials(log_path, exclude_baselines=True) == 3
        assert count_dsr_trials(log_path, exclude_baselines=False) == 5
        assert count_dsr_trials(log_path, venue="polymarket", exclude_baselines=True) == 2
        assert count_dsr_trials(log_path, venue="polymarket", exclude_baselines=False) == 3
        assert count_dsr_trials(log_path, venue="kalshi", exclude_baselines=True) == 1
        assert count_dsr_trials(log_path, venue="combined", exclude_baselines=True) == 0

        with pytest.raises(ValueError, match="venue"):
            count_dsr_trials(log_path, venue="unknown_venue")

    def test_factory_from_summary_handles_normal_and_degenerate_spiegelhalter(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        rng = np.random.default_rng(77)
        p = rng.uniform(0.1, 0.9, size=40)
        y = rng.binomial(1, p).astype(np.float64)
        cids = [f"evt_{i // 2:02d}" for i in range(40)]
        summary = evaluate_calibration(y, p, cids, n_bins=5, n_resamples=100, seed=42)

        rec = experiment_record_from_summary(
            experiment_id="factory_test_normal",
            stage="baseline",
            venue="polymarket",
            model_name="market_mid_raw",
            model_family="market_baseline",
            dataset_version="historical_v1",
            summary=summary,
            params={"n_bins": 5, "seed": 42},
        )
        assert rec.n_obs == 40
        assert rec.n_clusters == 20
        assert rec.brier_score == pytest.approx(summary.brier.estimate, abs=1e-15)
        assert rec.brier_ci_low == pytest.approx(summary.brier.ci_low, abs=1e-15)
        assert rec.brier_ci_high == pytest.approx(summary.brier.ci_high, abs=1e-15)
        assert rec.murphy_reliability == pytest.approx(
            summary.murphy_uniform.reliability, abs=1e-15
        )
        assert rec.murphy_resolution == pytest.approx(summary.murphy_uniform.resolution, abs=1e-15)
        assert rec.murphy_uncertainty == pytest.approx(
            summary.murphy_uniform.uncertainty, abs=1e-15
        )
        assert rec.log_loss == pytest.approx(summary.log_loss.estimate, abs=1e-15)
        assert rec.log_loss_ci_low == pytest.approx(summary.log_loss.ci_low, abs=1e-15)
        assert rec.log_loss_ci_high == pytest.approx(summary.log_loss.ci_high, abs=1e-15)
        assert rec.ece_uniform == pytest.approx(summary.ece_uniform.estimate, abs=1e-15)
        assert rec.ece_quantile == pytest.approx(summary.ece_quantile.estimate, abs=1e-15)
        assert rec.spiegelhalter_z == pytest.approx(summary.spiegelhalter.z_stat, abs=1e-15)
        assert rec.spiegelhalter_p == pytest.approx(summary.spiegelhalter.p_value, abs=1e-15)
        assert len(rec.git_sha) >= 4

        # Degenerate Spiegelhalter (p == 0.5 everywhere) -> z & p become None cleanly
        summary_degen = evaluate_calibration(
            [0, 1, 0, 1],
            [0.5, 0.5, 0.5, 0.5],
            ["e1", "e2", "e3", "e4"],
            n_bins=5,
            n_resamples=50,
            seed=42,
        )
        assert summary_degen.spiegelhalter.is_degenerate is True
        rec_degen = experiment_record_from_summary(
            experiment_id="factory_test_degen",
            stage="cv",
            venue="kalshi",
            model_name="const_half",
            model_family="baseline",
            dataset_version="synthetic_v1",
            summary=summary_degen,
            git_sha="deadbeef",
        )
        assert rec_degen.spiegelhalter_z is None
        assert rec_degen.spiegelhalter_p is None

        # Git SHA fallback when git fails
        def _fail_run(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("git missing")

        monkeypatch.setattr(subprocess, "run", _fail_run)
        assert resolve_git_sha() == "unknown"
