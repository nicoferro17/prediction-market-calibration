"""Offline unit tests for scripts/evaluate_baseline.py using synthetic Parquet files."""

from __future__ import annotations

import importlib.util
import math
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from pm_quant.evaluation import (
    EXPERIMENTS_LOG_COLUMNS,
    count_dsr_trials,
    load_experiments_log,
)
from pm_quant.ingest.historical_schema import (
    HistoricalSnapshotRecord,
    write_historical_parquet,
)
from pm_quant.ingest.schemas import Venue

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_baseline.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_baseline", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules["evaluate_baseline"] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _write_synthetic_venue_parquet(
    path: Path,
    *,
    venue: Venue,
    n_markets: int,
    seed: int,
) -> Path:
    """Create a valid HISTORICAL_CALIBRATION_SCHEMA_V1 Parquet with clustered & null event_ids."""
    rng = np.random.default_rng(seed)
    base_end = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    records: list[HistoricalSnapshotRecord] = []

    for idx in range(n_markets):
        p_val = float(rng.uniform(0.05, 0.95))
        p_dec = Decimal(f"{p_val:.6f}")
        y_val: Any = int(rng.binomial(1, p_val))
        tau_days_f = float(rng.uniform(0.2, 20.0))
        end_ts = base_end + timedelta(hours=idx)
        snap_ts = end_ts - timedelta(seconds=int(tau_days_f * 86_400))
        tau_dec = Decimal(f"{tau_days_f:.6f}")

        # Mix shared multi-market event_ids and None event_ids to test singleton protection
        event_id: str | None = None if idx % 5 == 0 else f"{venue}_evt_{idx // 2:03d}"

        records.append(
            HistoricalSnapshotRecord(
                venue=venue,
                market_id=f"{venue}_mkt_{idx:04d}",
                token_id=f"tok_{idx:04d}" if venue == "polymarket" else None,
                event_id=event_id,
                title=f"Synthetic {venue} market {idx}",
                category="economics",
                outcome_side="yes",
                outcome_label="Yes",
                is_yes_no=True,
                neg_risk=False if venue == "polymarket" else None,
                open_time_utc=snap_ts - timedelta(days=5),
                snapshot_ts_utc=snap_ts,
                end_time_utc=end_ts,
                tau_days=tau_dec,
                log1p_tau=math.log1p(float(tau_dec)),
                p_mkt=p_dec,
                vol_usd_le_t=Decimal("2500.00"),
                vol_contracts_le_t=Decimal("5000.00") if venue == "kalshi" else None,
                vol_unit="usd" if venue == "polymarket" else "contracts_notional",
                trade_count_le_t=42,
                price_source="data_v2" if venue == "polymarket" else "kalshi_candlesticks",
                outcome_y=y_val,
            )
        )

    return write_historical_parquet(records, path)


class TestEvaluateBaselineCLI:
    """Offline tests covering dry-run, CSV/report writing, duplicate guard, and HF download."""

    def test_dry_run_prints_metrics_without_writing_outputs(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        data_dir = tmp_path / "historical"
        _write_synthetic_venue_parquet(
            data_dir / "polymarket_v1.parquet", venue="polymarket", n_markets=30, seed=10
        )
        _write_synthetic_venue_parquet(
            data_dir / "kalshi_v1.parquet", venue="kalshi", n_markets=35, seed=20
        )
        log_path = tmp_path / "experiments_log.csv"
        report_path = tmp_path / "reports" / "week4_baseline_reliability.md"

        rc = _MODULE.main(
            [
                "--data-dir",
                str(data_dir),
                "--log-path",
                str(log_path),
                "--report-path",
                str(report_path),
                "--n-bins",
                "5",
                "--n-resamples",
                "100",
                "--seed",
                "42",
                "--dry-run",
            ]
        )
        assert rc == 0
        assert not log_path.exists()
        assert not report_path.exists()

        out = capsys.readouterr().out
        assert "[polymarket] N=30" in out
        assert "[kalshi] N=35" in out
        assert "Dry run enabled" in out

    def test_full_run_writes_two_baseline_entries_and_reliability_report(
        self,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "historical"
        _write_synthetic_venue_parquet(
            data_dir / "polymarket_v1.parquet", venue="polymarket", n_markets=32, seed=11
        )
        _write_synthetic_venue_parquet(
            data_dir / "kalshi_v1.parquet", venue="kalshi", n_markets=36, seed=22
        )
        log_path = tmp_path / "experiments_log.csv"
        report_path = tmp_path / "reports" / "week4_baseline_reliability.md"

        argv = [
            "--data-dir",
            str(data_dir),
            "--log-path",
            str(log_path),
            "--report-path",
            str(report_path),
            "--n-bins",
            "5",
            "--n-resamples",
            "100",
            "--seed",
            "42",
        ]
        assert _MODULE.main(argv) == 0
        assert log_path.is_file()
        assert report_path.is_file()

        frame = load_experiments_log(log_path)
        assert tuple(frame.columns) == EXPERIMENTS_LOG_COLUMNS
        assert frame.height == 2
        assert frame["experiment_id"].to_list() == [
            "baseline_market_mid_polymarket_v1",
            "baseline_market_mid_kalshi_v1",
        ]
        assert frame["stage"].to_list() == ["baseline", "baseline"]
        assert frame["venue"].to_list() == ["polymarket", "kalshi"]
        assert frame["model_name"].to_list() == ["market_mid_raw", "market_mid_raw"]
        assert frame["model_family"].to_list() == ["market_baseline", "market_baseline"]
        assert frame["dataset_version"].to_list() == ["historical_v1", "historical_v1"]
        assert frame["n_obs"].to_list() == [32, 36]
        assert count_dsr_trials(log_path, exclude_baselines=True) == 0
        assert count_dsr_trials(log_path, exclude_baselines=False) == 2

        report_text = report_path.read_text(encoding="utf-8")
        assert "## Polymarket — Reliability Curves" in report_text
        assert "## Kalshi — Reliability Curves" in report_text
        assert "### Uniform Binning" in report_text
        assert "### Quantile Binning" in report_text
        assert "## Murphy Brier Decomposition (Uniform 5-Bin & Exact)" in report_text

        # Re-running against the same log must fail due to duplicate experiment_id protection
        with pytest.raises(ValueError, match="Duplicate experiment_id"):
            _MODULE.main(argv)

    def test_download_hf_fetches_missing_parquets_and_respects_env_repo(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        source_cache = tmp_path / "hf_cache"
        poly_src = _write_synthetic_venue_parquet(
            source_cache / "polymarket_v1.parquet", venue="polymarket", n_markets=20, seed=31
        )
        kalshi_src = _write_synthetic_venue_parquet(
            source_cache / "kalshi_v1.parquet", venue="kalshi", n_markets=24, seed=32
        )

        calls: list[tuple[str, str, str]] = []

        def _fake_download(
            *,
            repo_id: str,
            filename: str,
            repo_type: str,
            token: str | None = None,
        ) -> str:
            _ = token
            calls.append((repo_id, filename, repo_type))
            if filename == "historical/polymarket_v1.parquet":
                return str(poly_src)
            if filename == "historical/kalshi_v1.parquet":
                return str(kalshi_src)
            raise AssertionError(f"Unexpected remote filename: {filename}")

        monkeypatch.setenv("HF_DATASET_REPO", "custom-org/custom-pm-dataset")
        data_dir = tmp_path / "local_data"
        log_path = tmp_path / "experiments_log.csv"
        report_path = tmp_path / "report.md"

        rc = _MODULE.main(
            [
                "--data-dir",
                str(data_dir),
                "--download-hf",
                "--log-path",
                str(log_path),
                "--report-path",
                str(report_path),
                "--n-bins",
                "5",
                "--n-resamples",
                "50",
            ],
            downloader=_fake_download,
        )
        assert rc == 0
        assert calls == [
            ("custom-org/custom-pm-dataset", "historical/polymarket_v1.parquet", "dataset"),
            ("custom-org/custom-pm-dataset", "historical/kalshi_v1.parquet", "dataset"),
        ]
        assert (data_dir / "polymarket_v1.parquet").is_file()
        assert (data_dir / "kalshi_v1.parquet").is_file()

    def test_missing_local_file_without_download_flag_and_leakage_rejection(
        self,
        tmp_path: Path,
    ) -> None:
        empty_dir = tmp_path / "missing"
        with pytest.raises(FileNotFoundError, match="--download-hf"):
            _MODULE.main(["--data-dir", str(empty_dir), "--dry-run"])

        # Inject forbidden leakage column -> assert_no_leakage_columns raises ValueError
        bad_parquet = tmp_path / "polymarket_v1.parquet"
        _write_synthetic_venue_parquet(bad_parquet, venue="polymarket", n_markets=12, seed=5)
        leaked = pl.read_parquet(bad_parquet).with_columns(pl.lit(123.0).alias("gamma_volume"))
        leaked.write_parquet(bad_parquet)

        with pytest.raises(ValueError, match="Forbidden anti-leakage column"):
            _MODULE.evaluate_venue_baseline("polymarket", bad_parquet, n_bins=5, n_resamples=20)

    def test_render_reliability_table_right_open_bracket_when_top_uniform_bin_empty(self) -> None:
        from pm_quant.evaluation import reliability_curve

        # All prices strictly below 0.80 -> top populated uniform bin is [0.700, 0.800), right-open
        y = [0, 1, 0, 1]
        p = [0.15, 0.45, 0.72, 0.78]
        curve_u = reliability_curve(y, p, n_bins=10, strategy="uniform")
        table_u = "\n".join(_MODULE._render_reliability_table(curve_u))
        assert "`[0.700, 0.800)`" in table_u
        assert "`[0.700, 0.800]`" not in table_u

        # Quantile curve closes its final bin on the right because it includes max(p)
        curve_q = reliability_curve(y, p, n_bins=4, strategy="quantile")
        table_q = "\n".join(_MODULE._render_reliability_table(curve_q))
        assert "0.780]`" in table_q

    def test_partial_duplicate_rolls_back_atomically_across_venues(self, tmp_path: Path) -> None:
        from pm_quant.evaluation import append_experiment_record

        data_dir = tmp_path / "historical"
        _write_synthetic_venue_parquet(
            data_dir / "polymarket_v1.parquet", venue="polymarket", n_markets=20, seed=41
        )
        kalshi_pq = _write_synthetic_venue_parquet(
            data_dir / "kalshi_v1.parquet", venue="kalshi", n_markets=20, seed=42
        )
        log_path = tmp_path / "experiments_log.csv"
        report_path = tmp_path / "report.md"

        # Pre-seed ONLY Kalshi so Polymarket would succeed individually while Kalshi collides
        kalshi_eval = _MODULE.evaluate_venue_baseline("kalshi", kalshi_pq, n_bins=5, n_resamples=50)
        append_experiment_record(kalshi_eval.record, log_path=log_path)

        with pytest.raises(ValueError, match="Duplicate experiment_id"):
            _MODULE.main(
                [
                    "--data-dir",
                    str(data_dir),
                    "--log-path",
                    str(log_path),
                    "--report-path",
                    str(report_path),
                    "--n-bins",
                    "5",
                    "--n-resamples",
                    "50",
                ]
            )

        # Log must remain strictly untouched (only the pre-seeded Kalshi row; no partial Polymarket)
        frame = load_experiments_log(log_path)
        assert frame["experiment_id"].to_list() == ["baseline_market_mid_kalshi_v1"]
        assert not report_path.exists()
