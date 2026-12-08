"""100% offline end-to-end tests for Week 3 Block 5 pipeline, verifier, and HF sync."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import polars as pl
import pytest

import pm_quant.ingest.hf_sync as hf_sync_mod
from pm_quant.ingest import (
    DEFAULT_HF_HISTORICAL_PREFIX,
    HF_DATASET_REPO_ENV,
    HF_TOKEN_ENV,
    SCHEMA_VERSION,
    BackfillPerimeter,
    BinaryOutcome,
    HistoricalSnapshotRecord,
    KalshiClient,
    PolymarketClient,
    compute_tau_metrics,
    parse_gamma_resolved_market,
    parse_kalshi_resolved_market,
    read_historical_duckdb,
    sample_variable_tau_snapshot_ts,
    upload_historical_parquet,
    validate_historical_parquet_for_upload,
    write_historical_parquet,
)

SENTINEL_TOKEN = "hf_SECRET_TEST"
TEST_REPO_ID = "Nicoferro17/prediction-market-calibration"
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


@dataclass(frozen=True)
class _FakeCommitInfo:
    commit_url: str


class _FakeHfApi:
    """Offline fake matching ``HfUploadApi``."""

    def __init__(
        self,
        *,
        return_value: object = _FakeCommitInfo(
            commit_url="https://huggingface.co/datasets/Nicoferro17/prediction-market-calibration/commit/hist123"
        ),
        error: Exception | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._return_value = return_value
        self._error = error

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str | None = None,
        commit_message: str | None = None,
    ) -> object:
        self.calls.append(
            {
                "path_or_fileobj": path_or_fileobj,
                "path_in_repo": path_in_repo,
                "repo_id": repo_id,
                "repo_type": repo_type,
                "commit_message": commit_message,
            }
        )
        if self._error is not None:
            raise self._error
        return self._return_value


def _load_script_module(name: str, filename: str) -> ModuleType:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    script_path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_snapshot_record(
    *,
    venue: str = "polymarket",
    market_id: str = "0xpoly_1",
    end_time_utc: datetime = datetime(2026, 6, 20, 12, 0, 0, tzinfo=UTC),
    snapshot_offset: timedelta = timedelta(days=3),
    p_mkt: Decimal = Decimal("0.55"),
    vol_usd_le_t: Decimal = Decimal("2500.00"),
    outcome_y: BinaryOutcome = 1,
    category: str = "Economics",
    title: str = "Will CPI print above 3.0%?",
) -> HistoricalSnapshotRecord:
    snap = end_time_utc - snapshot_offset
    tau_days, log1p_tau = compute_tau_metrics(snap, end_time_utc)
    is_poly = venue == "polymarket"
    return HistoricalSnapshotRecord(
        venue="polymarket" if is_poly else "kalshi",
        market_id=market_id,
        token_id=f"tok_{market_id}" if is_poly else None,
        event_id=f"evt_{market_id}",
        title=title,
        category=category,
        outcome_side="yes",
        outcome_label="Yes",
        is_yes_no=True,
        neg_risk=False if is_poly else None,
        fee_type="economics",
        open_time_utc=end_time_utc - timedelta(days=30),
        snapshot_ts_utc=snap,
        end_time_utc=end_time_utc,
        tau_days=tau_days,
        log1p_tau=log1p_tau,
        p_mkt=p_mkt,
        vol_usd_le_t=vol_usd_le_t,
        vol_contracts_le_t=None if is_poly else Decimal("4000.00"),
        vol_unit="usd" if is_poly else "contracts_notional",
        trade_count_le_t=25 if is_poly else None,
        trades_truncated=False,
        price_source="poly_v2" if is_poly else "kalshi_mid",
        outcome_y=outcome_y,
    )


def _write_valid_two_venue_parquets(tmp_path: Path) -> tuple[Path, Path]:
    poly_path = tmp_path / "polymarket_v1.parquet"
    kalshi_path = tmp_path / "kalshi_v1.parquet"
    write_historical_parquet(
        [
            _make_snapshot_record(
                venue="polymarket",
                market_id="0xpoly_short",
                snapshot_offset=timedelta(hours=8),
                p_mkt=Decimal("0.42"),
                vol_usd_le_t=Decimal("1800.00"),
                outcome_y=0,
            ),
            _make_snapshot_record(
                venue="polymarket",
                market_id="0xpoly_long",
                snapshot_offset=timedelta(days=12),
                p_mkt=Decimal("0.68"),
                vol_usd_le_t=Decimal("9200.00"),
                outcome_y=1,
            ),
        ],
        poly_path,
    )
    write_historical_parquet(
        [
            _make_snapshot_record(
                venue="kalshi",
                market_id="KXCPI-26JUN-T30",
                snapshot_offset=timedelta(hours=10),
                p_mkt=Decimal("0.51"),
                vol_usd_le_t=Decimal("3100.00"),
                outcome_y=1,
            ),
            _make_snapshot_record(
                venue="kalshi",
                market_id="KXHIGHNY-26JUN-T85",
                snapshot_offset=timedelta(days=4),
                p_mkt=Decimal("0.29"),
                vol_usd_le_t=Decimal("1400.00"),
                outcome_y=0,
                category="Weather",
                title="Will NYC high exceed 85F?",
            ),
        ],
        kalshi_path,
    )
    return poly_path, kalshi_path


# ---------------------------------------------------------------------------
# 1. End-to-end offline CLI pipeline -> Parquet -> 8/8 Verifier -> HF sync
# ---------------------------------------------------------------------------


def test_end_to_end_backfill_cli_verifier_and_hf_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Runs run_backfill.py end-to-end offline against mock HTTP and fake HfApi."""
    run_cli = _load_script_module("run_backfill", "run_backfill.py")
    verify_cli = _load_script_module("verify_historical_backfill", "verify_historical_backfill.py")

    start_dt = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)
    end_dt = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)
    perimeter = BackfillPerimeter(
        start_date_utc=start_dt,
        end_date_utc=end_dt,
        max_markets_per_venue=2,
        seed=42,
    )

    # Polymarket fixtures: 1 short-lived (18h -> guaranteed tau < 1d),
    # 1 multi-day, and 1 excluded 15m crypto market.
    poly_short_raw: dict[str, Any] = {
        "id": "g_short",
        "conditionId": "0xpoly_short_e2e",
        "question": "Will Fed speakers mention inflation today?",
        "slug": "fed-mention-short",
        "category": "Economics",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["1", "0"]',
        "clobTokenIds": json.dumps(["tok_yes_short", "tok_no_short"]),
        "startDate": "2026-06-14T18:00:00Z",
        "endDate": "2026-06-15T12:00:00Z",
        "closed": True,
        "enableOrderBook": True,
        "volume": "999999999",
        "events": [{"id": "evt_poly_short", "slug": "evt-poly-short"}],
    }
    poly_multi_raw: dict[str, Any] = {
        "id": "g_multi",
        "conditionId": "0xpoly_multi_e2e",
        "question": "Will June CPI exceed 2.8%?",
        "slug": "june-cpi-multi",
        "category": "Economics",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["0", "1"]',
        "clobTokenIds": json.dumps(["tok_yes_multi", "tok_no_multi"]),
        "startDate": "2026-05-01T00:00:00Z",
        "endDate": "2026-06-25T12:00:00Z",
        "closed": True,
        "enableOrderBook": True,
        "volume": "888888888",
        "events": [{"id": "evt_poly_multi", "slug": "evt-poly-multi"}],
    }
    poly_15m_raw: dict[str, Any] = {
        "id": "g_btc15m",
        "conditionId": "0xpoly_btc15m_excluded",
        "question": "Bitcoin Up or Down - 15 min",
        "slug": "btc-15m-updown",
        "category": "Crypto",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["1", "0"]',
        "clobTokenIds": json.dumps(["tok_btc1", "tok_btc2"]),
        "startDate": "2026-06-15T11:45:00Z",
        "endDate": "2026-06-15T12:00:00Z",
        "closed": True,
        "enableOrderBook": True,
    }

    poly_snaps: dict[str, int] = {}
    for raw in (poly_short_raw, poly_multi_raw):
        res = parse_gamma_resolved_market(raw)
        assert res is not None
        ts = sample_variable_tau_snapshot_ts(res, perimeter)
        assert ts is not None
        poly_snaps[res.metadata.market_id] = int(ts.timestamp())

    def poly_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gamma-api.polymarket.com":
            return httpx.Response(200, json=[poly_short_raw, poly_multi_raw, poly_15m_raw])
        if (
            request.url.host == "data-api.polymarket.com"
            and request.url.path == "/v2/prices-history"
        ):
            tid = request.url.params["token_id"]
            cid = "0xpoly_short_e2e" if tid == "tok_yes_short" else "0xpoly_multi_e2e"
            snap_s = poly_snaps[cid]
            return httpx.Response(
                200,
                json={
                    "data": [{"timestamp": snap_s - 60, "price": "0.62", "resolution_seconds": 60}]
                },
            )
        if request.url.host == "data-api.polymarket.com" and request.url.path == "/v2/trades":
            conds = request.url.params["condition"].split(",")
            trades_out: list[dict[str, Any]] = []
            for cid in conds:
                trades_out.append(
                    {
                        "condition_id": cid,
                        "token_id": "tok_yes_short" if "short" in cid else "tok_yes_multi",
                        "price": "0.60",
                        "size": "2500",
                        "usdc_size": "1500",
                        "timestamp": poly_snaps[cid] - 30,
                        "side": "BUY",
                    }
                )
            return httpx.Response(
                200,
                json={"data": trades_out, "pagination": {"has_more": False, "next_cursor": None}},
            )
        raise AssertionError(f"Unexpected Polymarket URL: {request.url}")

    # Kalshi fixtures: 1 pre-cutoff (<1d lifetime = 16h), 1 post-cutoff multi-day, 1 MVE combo
    kalshi_short_raw: dict[str, Any] = {
        "ticker": "KXCPI-26JUN10-SHORT",
        "event_ticker": "KXCPI-26JUN10",
        "title": "Will initial jobless claims fall below 220k?",
        "category": "Economics",
        "status": "settled",
        "market_type": "binary",
        "result": "yes",
        "open_time": "2026-06-09T20:00:00Z",
        "close_time": "2026-06-10T12:00:00Z",
        "settlement_ts": "2026-06-10T13:00:00Z",
        "volume": 9999999,
    }
    kalshi_post_raw: dict[str, Any] = {
        "ticker": "KXHIGHNY-26JUN22-T85",
        "event_ticker": "KXHIGHNY-26JUN22",
        "series_ticker": "KXHIGHNY",
        "title": "Will NYC max temperature exceed 85F?",
        "category": "Weather",
        "status": "settled",
        "market_type": "binary",
        "result": "no",
        "open_time": "2026-05-15T00:00:00Z",
        "close_time": "2026-06-22T12:00:00Z",
        "settlement_ts": "2026-06-22T14:00:00Z",
        "volume": 9999999,
    }
    kalshi_combo_raw: dict[str, Any] = {
        "ticker": "KXMVE-26JUN20-PARLAY",
        "event_ticker": "KXMVE-26JUN20",
        "title": "Parlay leg",
        "category": "Sports",
        "status": "settled",
        "market_type": "binary",
        "result": "yes",
        "open_time": "2026-06-10T00:00:00Z",
        "close_time": "2026-06-20T12:00:00Z",
        "settlement_ts": "2026-06-20T13:00:00Z",
    }

    kalshi_snaps: dict[str, int] = {}
    for raw in (kalshi_short_raw, kalshi_post_raw):
        res_k = parse_kalshi_resolved_market(raw)
        assert res_k is not None
        ts_k = sample_variable_tau_snapshot_ts(res_k, perimeter)
        assert ts_k is not None
        kalshi_snaps[res_k.metadata.market_id] = int(ts_k.timestamp())

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/historical/cutoff"):
            return httpx.Response(200, json={"market_settled_ts": "2026-06-15T00:00:00Z"})
        if path.endswith("/historical/markets"):
            return httpx.Response(200, json={"markets": [kalshi_short_raw], "cursor": ""})
        if path.endswith("/markets"):
            if request.url.params.get("series_ticker"):
                return httpx.Response(200, json={"markets": [], "cursor": ""})
            return httpx.Response(
                200, json={"markets": [kalshi_post_raw, kalshi_combo_raw], "cursor": ""}
            )
        if path.endswith("/markets/candlesticks"):
            return httpx.Response(
                200,
                json={
                    "markets": [
                        {
                            "market_ticker": "KXHIGHNY-26JUN22-T85",
                            "candlesticks": [
                                {
                                    "end_period_ts": kalshi_snaps["KXHIGHNY-26JUN22-T85"] - 60,
                                    "yes_bid": {"close_dollars": "0.3400"},
                                    "yes_ask": {"close_dollars": "0.3600"},
                                    "volume_fp": "5000.00",
                                }
                            ],
                        }
                    ]
                },
            )
        if path.endswith("/historical/markets/KXCPI-26JUN10-SHORT/candlesticks"):
            return httpx.Response(
                200,
                json={
                    "candlesticks": [
                        {
                            "end_period_ts": kalshi_snaps["KXCPI-26JUN10-SHORT"] - 60,
                            "yes_bid": {"close_dollars": "0.7000"},
                            "yes_ask": {"close_dollars": "0.7400"},
                            "volume_fp": "3000.00",
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected Kalshi URL: {request.url}")

    backfill_poly_mod = importlib.import_module("pm_quant.ingest.backfill_polymarket")
    backfill_kalshi_mod = importlib.import_module("pm_quant.ingest.backfill_kalshi")

    class _MockPolyClient(PolymarketClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(transport=httpx.MockTransport(poly_handler), max_retries=0, **kwargs)

    class _MockKalshiClient(KalshiClient):
        def __init__(self, **kwargs: Any) -> None:
            kwargs["min_interval_seconds"] = 0.0
            super().__init__(transport=httpx.MockTransport(kalshi_handler), max_retries=0, **kwargs)

    monkeypatch.setattr(backfill_poly_mod, "PolymarketClient", _MockPolyClient)
    monkeypatch.setattr(backfill_kalshi_mod, "KalshiClient", _MockKalshiClient)

    fake_api = _FakeHfApi()
    monkeypatch.setattr(hf_sync_mod, "HfApi", lambda token: fake_api)
    monkeypatch.setenv(HF_DATASET_REPO_ENV, TEST_REPO_ID)
    monkeypatch.setenv(HF_TOKEN_ENV, SENTINEL_TOKEN)

    out_dir = tmp_path / "historical"
    ckpt_dir = tmp_path / "cache"

    # 1) --dry-run + --upload-hf writes verified Parquet files and skips HF upload.
    rc_dry = run_cli.main(
        [
            "--venue",
            "all",
            "--start-date",
            "2026-06-01",
            "--end-date",
            "2026-07-01",
            "--max-markets-per-venue",
            "2",
            "--concurrency",
            "2",
            "--output-dir",
            str(out_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--dry-run",
            "--upload-hf",
        ]
    )
    dry_io = capsys.readouterr()
    assert rc_dry == 0, f"OUT:\n{dry_io.out}\nERR:\n{dry_io.err}"
    assert fake_api.calls == []
    assert "Skipping Hugging Face upload" in dry_io.out

    poly_parquet = out_dir / "polymarket_v1.parquet"
    kalshi_parquet = out_dir / "kalshi_v1.parquet"
    assert poly_parquet.is_file()
    assert kalshi_parquet.is_file()

    # 2) Full run with --upload-hf resumes from checkpoints (0 duplicate rows) and uploads both.
    rc_up = run_cli.main(
        [
            "--venue",
            "all",
            "--start-date",
            "2026-06-01",
            "--end-date",
            "2026-07-01",
            "--max-markets-per-venue",
            "2",
            "--concurrency",
            "2",
            "--output-dir",
            str(out_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--upload-hf",
        ]
    )
    up_io = capsys.readouterr()
    assert rc_up == 0, f"OUT:\n{up_io.out}\nERR:\n{up_io.err}"
    assert SENTINEL_TOKEN not in up_io.out and SENTINEL_TOKEN not in up_io.err
    assert len(fake_api.calls) == 2
    assert [c["path_in_repo"] for c in fake_api.calls] == [
        "historical/polymarket_v1.parquet",
        "historical/kalshi_v1.parquet",
    ]
    assert all(c["repo_type"] == "dataset" for c in fake_api.calls)

    # 3) Verify DuckDB glob verification (8/8 PASS) and markdown output + step summary.
    md_out = tmp_path / "verify_summary.md"
    step_summary = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))
    rc_ver = verify_cli.main(
        [
            f"{out_dir}/*.parquet",
            "--markdown-out",
            str(md_out),
            "--write-step-summary",
        ]
    )
    assert rc_ver == 0
    report = verify_cli.verify_historical_backfill(f"{out_dir}/*.parquet")
    assert report.ok is True
    assert all(report.checks.values())
    assert len(report.checks) == 8
    assert report.total_rows == 4
    assert report.rows_by_venue == {"kalshi": 2, "polymarket": 2}
    assert report.short_tau_lt_1d_count >= 2
    assert "Historical Backfill Verification (PASS)" in md_out.read_text(encoding="utf-8")
    assert step_summary.read_text(encoding="utf-8") == md_out.read_text(encoding="utf-8")

    merged = read_historical_duckdb(f"{out_dir}/*.parquet")
    assert merged.height == 4

    # 4) Test --upload-only directly on verified file and dry-run skip.
    fake_api.calls.clear()
    assert run_cli.main(["--upload-only", str(poly_parquet), "--dry-run"]) == 0
    assert fake_api.calls == []
    assert run_cli.main(["--upload-only", str(poly_parquet)]) == 0
    assert len(fake_api.calls) == 1


# ---------------------------------------------------------------------------
# 2. Explicit failure tests for all 8 DuckDB verifier invariants
# ---------------------------------------------------------------------------


def test_verifier_catches_all_eight_invariant_violations(tmp_path: Path) -> None:
    """Explicitly fails with exit code != 0 on each invariant breach."""
    verify_cli = _load_script_module("verify_historical_backfill", "verify_historical_backfill.py")
    poly_path, kalshi_path = _write_valid_two_venue_parquets(tmp_path)
    base_df = pl.concat([pl.read_parquet(poly_path), pl.read_parquet(kalshi_path)])

    # (a1) Bad schema_version
    bad_schema_path = tmp_path / "bad_schema.parquet"
    base_df.with_columns(pl.lit("v2").alias("schema_version")).write_parquet(bad_schema_path)
    rep_a1 = verify_cli.verify_historical_backfill(bad_schema_path)
    assert rep_a1.ok is False
    assert rep_a1.checks["schema_version_v1"] is False
    assert verify_cli.main([str(bad_schema_path)]) == 1

    # (a2) 0-row Parquet
    empty_path = tmp_path / "empty.parquet"
    base_df.head(0).write_parquet(empty_path)
    rep_a2 = verify_cli.verify_historical_backfill(empty_path)
    assert rep_a2.ok is False
    assert rep_a2.checks["schema_version_v1"] is False

    # (b) Duplicate (venue, market_id)
    dup_path = tmp_path / "dup.parquet"
    pl.concat([base_df, base_df.head(1)]).write_parquet(dup_path)
    rep_b = verify_cli.verify_historical_backfill(dup_path)
    assert rep_b.ok is False
    assert rep_b.checks["no_duplicates"] is False
    assert verify_cli.main([str(dup_path)]) == 1

    # (c) vol_usd_le_t = 500 (< 1000)
    low_vol_path = tmp_path / "low_vol.parquet"
    base_df.with_columns(
        pl.when(pl.col("market_id") == "0xpoly_short")
        .then(pl.lit(Decimal("500.00"), dtype=pl.Decimal(18, 2)))
        .otherwise(pl.col("vol_usd_le_t"))
        .alias("vol_usd_le_t")
    ).write_parquet(low_vol_path)
    rep_c = verify_cli.verify_historical_backfill(low_vol_path)
    assert rep_c.ok is False
    assert rep_c.checks["min_point_in_time_volume"] is False
    assert verify_cli.main([str(low_vol_path)]) == 1

    # (d) p_mkt = 0.995 (> 0.99)
    bad_price_path = tmp_path / "bad_price.parquet"
    base_df.with_columns(
        pl.when(pl.col("market_id") == "0xpoly_short")
        .then(pl.lit(Decimal("0.995000"), dtype=pl.Decimal(12, 6)))
        .otherwise(pl.col("p_mkt"))
        .alias("p_mkt")
    ).write_parquet(bad_price_path)
    rep_d = verify_cli.verify_historical_backfill(bad_price_path)
    assert rep_d.ok is False
    assert rep_d.checks["price_in_bounds"] is False
    assert verify_cli.main([str(bad_price_path)]) == 1

    # (e) Non-positive tau_days and snapshot_ts_utc >= end_time_utc
    bad_tau_path = tmp_path / "bad_tau.parquet"
    base_df.with_columns(
        pl.when(pl.col("market_id") == "0xpoly_short")
        .then(pl.lit(Decimal("0.000000"), dtype=pl.Decimal(12, 6)))
        .otherwise(pl.col("tau_days"))
        .alias("tau_days"),
        pl.when(pl.col("market_id") == "0xpoly_long")
        .then(pl.col("end_time_utc"))
        .otherwise(pl.col("snapshot_ts_utc"))
        .alias("snapshot_ts_utc"),
    ).write_parquet(bad_tau_path)
    rep_e = verify_cli.verify_historical_backfill(bad_tau_path)
    assert rep_e.ok is False
    assert rep_e.checks["positive_tau_and_causal_ts"] is False

    # (f) Missing tau < 1d fails by default, passes when allow_no_short_tau=True
    no_short_path = tmp_path / "no_short_tau.parquet"
    base_df.filter(pl.col("tau_days") >= 1).write_parquet(no_short_path)
    rep_f_fail = verify_cli.verify_historical_backfill(no_short_path)
    assert rep_f_fail.ok is False
    assert rep_f_fail.checks["short_tau_lt_1d_coverage"] is False
    assert verify_cli.main([str(no_short_path)]) == 1
    assert verify_cli.main([str(no_short_path), "--allow-no-short-tau"]) == 0

    # (g1) Invalid outcome_y = 2
    bad_outcome_path = tmp_path / "bad_outcome.parquet"
    base_df.with_columns(
        pl.when(pl.col("market_id") == "0xpoly_short")
        .then(pl.lit(2, dtype=pl.UInt8))
        .otherwise(pl.col("outcome_y"))
        .alias("outcome_y")
    ).write_parquet(bad_outcome_path)
    rep_g1 = verify_cli.verify_historical_backfill(bad_outcome_path)
    assert rep_g1.ok is False
    assert rep_g1.checks["valid_outcomes_and_no_leakage_columns"] is False

    # (g2) Forbidden column gamma_volume
    leaky_col_path = tmp_path / "gamma_vol_leak.parquet"
    base_df.with_columns(pl.lit(999999.0).alias("gamma_volume")).write_parquet(leaky_col_path)
    rep_g2 = verify_cli.verify_historical_backfill(leaky_col_path)
    assert rep_g2.ok is False
    assert rep_g2.checks["valid_outcomes_and_no_leakage_columns"] is False
    assert any("gamma_volume" in msg for msg in rep_g2.failures)
    assert verify_cli.main([str(leaky_col_path)]) == 1

    # (h) KXMVE* combo and 15m crypto market
    excluded_path = tmp_path / "excluded.parquet"
    base_df.with_columns(
        pl.when(pl.col("market_id") == "KXCPI-26JUN-T30")
        .then(pl.lit("KXMVE-PARLAY-1"))
        .when(pl.col("market_id") == "0xpoly_short")
        .then(pl.lit("KXBTC15M-26JUN"))
        .otherwise(pl.col("market_id"))
        .alias("market_id")
    ).write_parquet(excluded_path)
    rep_h = verify_cli.verify_historical_backfill(excluded_path)
    assert rep_h.ok is False
    assert rep_h.checks["no_excluded_markets"] is False
    assert verify_cli.main([str(tmp_path / "does_not_exist.parquet")]) == 1


# ---------------------------------------------------------------------------
# 3. Historical HF sync validation & HF_TOKEN redaction tests
# ---------------------------------------------------------------------------


def test_historical_hf_sync_validation_and_token_redaction(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates filenames/DuckDB/leakage pre-upload and never leaks HF_TOKEN."""
    poly_path, kalshi_path = _write_valid_two_venue_parquets(tmp_path)
    assert DEFAULT_HF_HISTORICAL_PREFIX == "historical"
    assert validate_historical_parquet_for_upload(poly_path) == 2
    assert validate_historical_parquet_for_upload(kalshi_path) == 2

    fake_api = _FakeHfApi()
    monkeypatch.delenv(HF_DATASET_REPO_ENV, raising=False)
    monkeypatch.delenv(HF_TOKEN_ENV, raising=False)

    # Pre-upload rejections never touch fake_api.
    with pytest.raises(FileNotFoundError):
        upload_historical_parquet(
            tmp_path / "polymarket_v99.parquet",
            repo_id=TEST_REPO_ID,
            token=SENTINEL_TOKEN,
            api=fake_api,
        )

    bad_dir = tmp_path / "polymarket_v1.parquet_dir"
    bad_dir.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        validate_historical_parquet_for_upload(bad_dir)

    for bad_name in ("polymarket.parquet", "latest_v1.parquet", "kalshi_v1.csv"):
        bad_path = tmp_path / bad_name
        bad_path.write_bytes(poly_path.read_bytes())
        with pytest.raises(ValueError, match="strictly match"):
            upload_historical_parquet(
                bad_path,
                repo_id=TEST_REPO_ID,
                token=SENTINEL_TOKEN,
                api=fake_api,
            )

    empty_file = tmp_path / "kalshi_v2.parquet"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="0 bytes"):
        validate_historical_parquet_for_upload(empty_file)

    corrupt_file = tmp_path / "kalshi_v3.parquet"
    corrupt_file.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="DuckDB"):
        validate_historical_parquet_for_upload(corrupt_file)

    zero_rows = tmp_path / "polymarket_v2.parquet"
    pl.read_parquet(poly_path).head(0).write_parquet(zero_rows)
    with pytest.raises(ValueError, match="0 rows"):
        validate_historical_parquet_for_upload(zero_rows)

    null_schema = tmp_path / "polymarket_v3.parquet"
    pl.DataFrame(
        {
            "schema_version": [SCHEMA_VERSION, None],
            "venue": ["polymarket", "polymarket"],
            "market_id": ["a", "b"],
        }
    ).write_parquet(null_schema)
    with pytest.raises(ValueError, match="null"):
        validate_historical_parquet_for_upload(null_schema)

    leaky_file = tmp_path / "polymarket_v4.parquet"
    pl.read_parquet(poly_path).with_columns(pl.lit(1.0).alias("gamma_volume")).write_parquet(
        leaky_file
    )
    with pytest.raises(ValueError, match="Forbidden"):
        validate_historical_parquet_for_upload(leaky_file)

    dup_file = tmp_path / "polymarket_v5.parquet"
    df_p = pl.read_parquet(poly_path)
    pl.concat([df_p, df_p.head(1)]).write_parquet(dup_file)
    with pytest.raises(ValueError, match="duplicate"):
        validate_historical_parquet_for_upload(dup_file)

    assert fake_api.calls == []

    # Credential & secret redaction checks.
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ValueError) as missing_repo:
            upload_historical_parquet(poly_path, token=SENTINEL_TOKEN, api=fake_api)
        assert SENTINEL_TOKEN not in str(missing_repo.value)

        with pytest.raises(ValueError, match=HF_TOKEN_ENV):
            upload_historical_parquet(poly_path, repo_id=TEST_REPO_ID, api=fake_api)

        ok_ref = upload_historical_parquet(
            poly_path,
            repo_id=TEST_REPO_ID,
            token=SENTINEL_TOKEN,
            api=fake_api,
        )
        assert SENTINEL_TOKEN not in ok_ref
        assert len(fake_api.calls) == 1
        assert fake_api.calls[0]["path_in_repo"] == "historical/polymarket_v1.parquet"

        leaking_api = _FakeHfApi(error=RuntimeError(f"401 Unauthorized: {SENTINEL_TOKEN}"))
        with pytest.raises(RuntimeError) as err:
            upload_historical_parquet(
                kalshi_path,
                repo_id=TEST_REPO_ID,
                token=SENTINEL_TOKEN,
                api=leaking_api,
            )
        assert SENTINEL_TOKEN not in str(err.value)
        assert "[REDACTED]" in str(err.value)

    assert SENTINEL_TOKEN not in caplog.text


def test_verifier_enforces_buffer_tau_consistency_and_settlement_ts_leakage(
    tmp_path: Path,
) -> None:
    """Invariant (e) rejects <2h buffer and tau_days mismatch; (g) rejects settlement_ts."""
    verify_cli = _load_script_module("verify_historical_backfill", "verify_historical_backfill.py")
    poly_path, kalshi_path = _write_valid_two_venue_parquets(tmp_path)
    base_df = pl.concat([pl.read_parquet(poly_path), pl.read_parquet(kalshi_path)])

    # (e1) Snapshot 30 minutes before end_time_utc violates 2h pre-resolution buffer.
    inside_buffer_path = tmp_path / "inside_buffer.parquet"
    write_historical_parquet(
        [
            _make_snapshot_record(
                venue="polymarket",
                market_id="0xinside_30m",
                snapshot_offset=timedelta(minutes=30),
                p_mkt=Decimal("0.55"),
                vol_usd_le_t=Decimal("2000.00"),
                outcome_y=1,
            )
        ],
        inside_buffer_path,
    )
    rep_buf = verify_cli.verify_historical_backfill(inside_buffer_path)
    assert rep_buf.ok is False
    assert rep_buf.checks["positive_tau_and_causal_ts"] is False
    assert verify_cli.main([str(inside_buffer_path)]) == 1

    # (e2) Tampered tau_days inconsistent with (end_time_utc - snapshot_ts_utc) / 86400.
    tau_mismatch_path = tmp_path / "tau_mismatch.parquet"
    base_df.with_columns(
        pl.when(pl.col("market_id") == "0xpoly_long")
        .then(pl.lit(Decimal("9.500000"), dtype=pl.Decimal(12, 6)))
        .otherwise(pl.col("tau_days"))
        .alias("tau_days")
    ).write_parquet(tau_mismatch_path)
    rep_tau = verify_cli.verify_historical_backfill(tau_mismatch_path)
    assert rep_tau.ok is False
    assert rep_tau.checks["positive_tau_and_causal_ts"] is False

    # (g) settlement_ts and settlement_ts_utc leakage columns must fail invariant (g).
    for col_name in ("settlement_ts", "settlement_ts_utc"):
        leak_path = tmp_path / f"leak_{col_name}.parquet"
        base_df.with_columns(pl.lit("2026-07-01T00:00:00Z").alias(col_name)).write_parquet(
            leak_path
        )
        rep_leak = verify_cli.verify_historical_backfill(leak_path)
        assert rep_leak.ok is False
        assert rep_leak.checks["valid_outcomes_and_no_leakage_columns"] is False
        assert any(col_name in msg for msg in rep_leak.failures)


def test_run_backfill_skips_all_hf_uploads_when_combined_verification_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With --venue all --upload-hf, zero files upload if combined cross-venue check fails."""
    run_cli = _load_script_module("run_backfill", "run_backfill.py")
    verify_cli = _load_script_module("verify_historical_backfill", "verify_historical_backfill.py")

    poly_rec = _make_snapshot_record(
        venue="polymarket",
        market_id="0xpoly_gate",
        snapshot_offset=timedelta(hours=6),
        p_mkt=Decimal("0.45"),
        vol_usd_le_t=Decimal("2000.00"),
        outcome_y=1,
    )
    kalshi_rec = _make_snapshot_record(
        venue="kalshi",
        market_id="KXCPI-GATE-1",
        snapshot_offset=timedelta(hours=8),
        p_mkt=Decimal("0.55"),
        vol_usd_le_t=Decimal("2500.00"),
        outcome_y=0,
    )

    async def _fake_run_venue(
        venue: str,
        perimeter: BackfillPerimeter,
        args: Any,
    ) -> list[HistoricalSnapshotRecord]:
        return [poly_rec] if venue == "polymarket" else [kalshi_rec]

    real_verify = verify_cli.verify_historical_backfill
    verify_calls: list[Any] = []

    def _fail_combined_verify(parquet_inputs: Any, **kwargs: Any) -> Any:
        verify_calls.append(parquet_inputs)
        if isinstance(parquet_inputs, list):
            report = real_verify(parquet_inputs, **kwargs)
            return verify_cli.HistoricalVerificationReport(
                matched_files=report.matched_files,
                total_size_bytes=report.total_size_bytes,
                total_rows=report.total_rows,
                rows_by_venue=report.rows_by_venue,
                rows_by_category=report.rows_by_category,
                rows_by_tau_bucket=report.rows_by_tau_bucket,
                short_tau_lt_1d_count=report.short_tau_lt_1d_count,
                truncated_volume_count=report.truncated_volume_count,
                checks={**report.checks, "no_duplicates": False},
                failures=("(b) Simulated combined verification failure.",),
                allow_no_short_tau=report.allow_no_short_tau,
            )
        return real_verify(parquet_inputs, **kwargs)

    fake_api = _FakeHfApi()
    monkeypatch.setattr(run_cli, "_run_venue_backfill", _fake_run_venue)
    monkeypatch.setattr(verify_cli, "verify_historical_backfill", _fail_combined_verify)
    monkeypatch.setattr(hf_sync_mod, "HfApi", lambda token: fake_api)
    monkeypatch.setenv(HF_DATASET_REPO_ENV, TEST_REPO_ID)
    monkeypatch.setenv(HF_TOKEN_ENV, SENTINEL_TOKEN)

    rc = run_cli.main(
        [
            "--venue",
            "all",
            "--start-date",
            "2026-06-01",
            "--end-date",
            "2026-07-01",
            "--max-markets-per-venue",
            "1",
            "--output-dir",
            str(tmp_path / "out"),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--upload-hf",
        ]
    )
    assert rc == 1
    assert len(verify_calls) == 3  # polymarket, kalshi, combined
    assert fake_api.calls == []  # ZERO uploads before combined verification passes!
