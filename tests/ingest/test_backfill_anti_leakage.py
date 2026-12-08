"""100% offline anti-leakage and anti-duplication suite for Week 3 Block 4.

Pure methodological functions (``apply_backfill_guards``,
``assert_no_leakage_columns``, ``classify_tau_bucket``,
``sample_variable_tau_snapshot_ts``, ``extract_asof_price``,
``compute_point_in_time_volume_usd``) are NEVER mocked here. HTTP mocking via
``httpx.MockTransport`` is restricted strictly to the end-to-end Gamma volume
lookahead test.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast

import httpx
import polars as pl
import pytest

from pm_quant.ingest import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    REASON_DUPLICATE_MARKET,
    REASON_INSUFFICIENT_POINT_IN_TIME_VOLUME,
    REASON_INVALID_OUTCOME,
    REASON_ORACLE_DELAY_OR_NON_POSITIVE_TAU,
    REASON_PRICE_OUT_OF_BOUNDS,
    TAU_BUCKET_ORDER,
    BackfillAuditReport,
    BackfillPerimeter,
    BinaryOutcome,
    HistoricalSnapshotRecord,
    PolymarketClient,
    TradeRecord,
    Venue,
    apply_backfill_guards,
    assert_no_leakage_columns,
    backfill_polymarket,
    classify_tau_bucket,
    compute_point_in_time_volume_usd,
    compute_tau_metrics,
    historical_records_to_frame,
    parse_gamma_market,
    parse_gamma_resolved_market,
    parse_kalshi_resolved_market,
    sample_variable_tau_snapshot_ts,
)

BASE_START = datetime(2026, 5, 1, 0, 0, 0, tzinfo=UTC)
BASE_END = datetime(2026, 11, 1, 0, 0, 0, tzinfo=UTC)


def _make_perimeter(**overrides: Any) -> BackfillPerimeter:
    defaults: dict[str, Any] = {
        "start_date_utc": BASE_START,
        "end_date_utc": BASE_END,
    }
    defaults.update(overrides)
    return BackfillPerimeter(**defaults)


def _make_record(
    *,
    venue: Venue = "polymarket",
    market_id: str = "0xmkt_001",
    end_time_utc: datetime = datetime(2026, 9, 30, 12, 0, 0, tzinfo=UTC),
    snapshot_offset: timedelta = timedelta(days=5),
    p_mkt: Decimal = Decimal("0.55"),
    vol_usd_le_t: Decimal = Decimal("1500.00"),
    outcome_y: BinaryOutcome = 1,
    trades_truncated: bool = False,
) -> HistoricalSnapshotRecord:
    snapshot_ts_utc = end_time_utc - snapshot_offset
    tau_days, log1p_tau = compute_tau_metrics(snapshot_ts_utc, end_time_utc)
    return HistoricalSnapshotRecord(
        venue=venue,
        market_id=market_id,
        token_id=f"tok_{market_id}" if venue == "polymarket" else None,
        event_id=f"evt_{market_id}",
        title=f"Market {market_id}",
        category="Economics",
        outcome_side="yes",
        outcome_label="Yes",
        is_yes_no=True,
        neg_risk=False if venue == "polymarket" else None,
        fee_type="economics",
        open_time_utc=end_time_utc - timedelta(days=90),
        snapshot_ts_utc=snapshot_ts_utc,
        end_time_utc=end_time_utc,
        tau_days=tau_days,
        log1p_tau=log1p_tau,
        p_mkt=p_mkt,
        vol_usd_le_t=vol_usd_le_t,
        vol_contracts_le_t=Decimal("2000.00") if venue == "kalshi" else None,
        vol_unit="usd" if venue == "polymarket" else "contracts_notional",
        trade_count_le_t=18 if venue == "polymarket" else None,
        trades_truncated=trades_truncated,
        price_source="poly_v2" if venue == "polymarket" else "kalshi_mid",
        outcome_y=outcome_y,
    )


# ---------------------------------------------------------------------------
# 1. Exact Decimal cut-offs (vol_usd_le_t & p_mkt)
# ---------------------------------------------------------------------------


def test_exact_decimal_volume_and_price_cutoffs() -> None:
    """Enforces exact inclusive Decimal boundaries on vol_usd_le_t and p_mkt."""
    perimeter = _make_perimeter()

    rec_vol_drop = _make_record(market_id="vol_999_99", vol_usd_le_t=Decimal("999.99"))
    rec_vol_keep = _make_record(market_id="vol_1000_00", vol_usd_le_t=Decimal("1000.00"))
    rec_p_low_drop = _make_record(market_id="p_0009999", p_mkt=Decimal("0.009999"))
    rec_p_low_keep = _make_record(market_id="p_001", p_mkt=Decimal("0.01"))
    rec_p_high_keep = _make_record(market_id="p_099", p_mkt=Decimal("0.99"))
    rec_p_high_drop = _make_record(market_id="p_0990001", p_mkt=Decimal("0.990001"))

    kept, report = apply_backfill_guards(
        [
            rec_vol_drop,
            rec_vol_keep,
            rec_p_low_drop,
            rec_p_low_keep,
            rec_p_high_keep,
            rec_p_high_drop,
        ],
        perimeter,
    )

    assert isinstance(report, BackfillAuditReport)
    assert [r.market_id for r in kept] == ["p_001", "p_099", "vol_1000_00"]
    assert report.input_count == 6
    assert report.kept_count == 3
    assert report.dropped_by_reason == {
        REASON_INSUFFICIENT_POINT_IN_TIME_VOLUME: 1,
        REASON_PRICE_OUT_OF_BOUNDS: 2,
    }
    assert report.kept_count + sum(report.dropped_by_reason.values()) == report.input_count


# ---------------------------------------------------------------------------
# 2. Anti-duplication (1 row per (venue, market_id))
# ---------------------------------------------------------------------------


def test_duplicate_market_raises_value_error_and_drop_mode_keeps_first() -> None:
    """Rejects >= 2 snapshots for the same (venue, market_id) even across different tau."""
    perimeter = _make_perimeter()
    rec_1d = _make_record(market_id="0xdup_mkt", snapshot_offset=timedelta(days=1))
    rec_7d = _make_record(market_id="0xdup_mkt", snapshot_offset=timedelta(days=7))

    with pytest.raises(ValueError, match="Duplicate historical snapshot key"):
        apply_backfill_guards([rec_1d, rec_7d], perimeter, on_duplicate="raise")

    with pytest.raises(ValueError, match="Duplicate historical snapshot key"):
        historical_records_to_frame([rec_1d, rec_7d])

    # Explicit on_duplicate='drop' keeps first occurrence and logs duplicate_market.
    kept_drop, report_drop = apply_backfill_guards([rec_1d, rec_7d], perimeter, on_duplicate="drop")
    assert len(kept_drop) == 1
    assert kept_drop[0].tau_days == rec_1d.tau_days
    assert report_drop.dropped_by_reason == {REASON_DUPLICATE_MARKET: 1}
    assert report_drop.kept_count == 1

    # Same market_id across distinct venues is valid (distinct (venue, market_id)).
    rec_kalshi = _make_record(
        venue="kalshi", market_id="0xdup_mkt", snapshot_offset=timedelta(days=7)
    )
    kept_cross, report_cross = apply_backfill_guards([rec_1d, rec_kalshi], perimeter)
    assert [(r.venue, r.market_id) for r in kept_cross] == [
        ("kalshi", "0xdup_mkt"),
        ("polymarket", "0xdup_mkt"),
    ]
    assert report_cross.kept_by_venue == {"kalshi": 1, "polymarket": 1}

    with pytest.raises(ValueError, match="on_duplicate"):
        apply_backfill_guards([], perimeter, on_duplicate=cast(Any, "ignore"))


# ---------------------------------------------------------------------------
# 3. End-to-end Gamma volume anti-leakage (Gamma=5M vs /v2/trades<=t=$400)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_to_end_gamma_volume_leakage_is_rejected() -> None:
    """Gamma volume=5M / liquidity=250k with only $400 trades <= t_i is dropped."""
    perimeter = _make_perimeter(
        start_date_utc=datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC),
        end_date_utc=datetime(2026, 6, 30, 23, 59, 59, tzinfo=UTC),
        min_vol_usd=Decimal("1000"),
        max_markets_per_venue=5,
    )
    condition_id = "0xgamma_whale_trap"
    token_yes = "tok_yes_whale_trap"
    raw_gamma: dict[str, Any] = {
        "id": "gamma_whale",
        "conditionId": condition_id,
        "question": "Will CPI print above 3.0%?",
        "slug": "cpi-above-3",
        "category": "Economics",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["1", "0"]',
        "clobTokenIds": json.dumps([token_yes, "tok_no_whale_trap"]),
        "startDate": "2026-05-01T00:00:00Z",
        "endDate": "2026-06-20T12:00:00Z",
        "closed": True,
        "active": False,
        "enableOrderBook": True,
        "negRisk": False,
        "volume": "5000000",
        "volumeNum": 5_000_000.0,
        "liquidity": "250000",
        "events": [{"id": "evt_whale", "slug": "evt-whale"}],
    }

    # Verify Week 1 parse_gamma_market() anti-leakage invariant remains untouched.
    meta = parse_gamma_market(raw_gamma)
    for forbidden in ("volume", "volumeNum", "liquidity", "outcomePrices"):
        assert forbidden not in meta.extra

    resolved_mkt = parse_gamma_resolved_market(raw_gamma)
    assert resolved_mkt is not None
    sampled_ts = sample_variable_tau_snapshot_ts(resolved_mkt, perimeter)
    assert sampled_ts is not None
    snap_epoch = int(sampled_ts.timestamp())

    # Pure volume calculation sees $400 <= t_i and ignores $10,000 at t_i + 1s.
    pure_trades = [
        TradeRecord(
            venue="polymarket",
            market_id=condition_id,
            token_id=token_yes,
            ts_utc=sampled_ts - timedelta(minutes=5),
            price=Decimal("0.50"),
            size=Decimal("400"),
            notional_usd=Decimal("400"),
            side="buy",
        ),
        TradeRecord(
            venue="polymarket",
            market_id=condition_id,
            token_id=token_yes,
            ts_utc=sampled_ts + timedelta(seconds=1),
            price=Decimal("0.50"),
            size=Decimal("10000"),
            notional_usd=Decimal("10000"),
            side="buy",
        ),
    ]
    vol_usd, count = compute_point_in_time_volume_usd(pure_trades, condition_id, sampled_ts)
    assert vol_usd == Decimal("400")
    assert count == 1

    # Pure guard drops a record with vol_usd_le_t=$400 under insufficient_point_in_time_volume.
    candidate_rec = _make_record(
        market_id=condition_id,
        end_time_utc=datetime(2026, 6, 20, 12, 0, 0, tzinfo=UTC),
        snapshot_offset=datetime(2026, 6, 20, 12, 0, 0, tzinfo=UTC) - sampled_ts,
        vol_usd_le_t=vol_usd,
    )
    kept_pure, report_pure = apply_backfill_guards([candidate_rec], perimeter)
    assert kept_pure == []
    assert report_pure.dropped_by_reason == {REASON_INSUFFICIENT_POINT_IN_TIME_VOLUME: 1}

    # End-to-end orchestrator using MockTransport only for HTTP returns empty list.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gamma-api.polymarket.com":
            return httpx.Response(200, json=[raw_gamma])
        if (
            request.url.host == "data-api.polymarket.com"
            and request.url.path == "/v2/prices-history"
        ):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": snap_epoch - 120, "price": "0.52", "resolution_seconds": 60}
                    ],
                    "pagination": {"has_more": False, "next_cursor": None},
                },
            )
        if request.url.host == "data-api.polymarket.com" and request.url.path == "/v2/trades":
            assert request.url.params.get("taker_only") == "true"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "condition_id": condition_id,
                            "token_id": token_yes,
                            "price": "0.50",
                            "size": "400",
                            "usdc_size": "400",
                            "timestamp": snap_epoch - 60,
                            "side": "BUY",
                        },
                        {
                            "condition_id": condition_id,
                            "token_id": token_yes,
                            "price": "0.50",
                            "size": "10000",
                            "usdc_size": "10000",
                            "timestamp": snap_epoch + 1,
                            "side": "BUY",
                        },
                    ],
                    "pagination": {"has_more": False, "next_cursor": None},
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    async with PolymarketClient(
        transport=httpx.MockTransport(handler), max_retries=0
    ) as poly_client:
        orchestrated = await backfill_polymarket(perimeter, client=poly_client, max_gamma_pages=1)
    assert orchestrated == []


# ---------------------------------------------------------------------------
# 4. Anti-oracle delay, tau consistency, invalid outcomes & settlement_ts
# ---------------------------------------------------------------------------


def test_anti_oracle_delay_and_settlement_ts_invariance() -> None:
    """Rejects snapshots inside pre-resolution buffer and preserves tau invariance to settlement."""
    perimeter = _make_perimeter(pre_resolution_buffer_hours=2)

    # Snapshot 30 minutes before end_time_utc (inside 2h buffer) -> dropped.
    rec_inside_buffer = _make_record(
        market_id="inside_buffer_30m",
        snapshot_offset=timedelta(minutes=30),
    )
    # Exact 2h buffer boundary -> kept.
    rec_exact_buffer = _make_record(
        market_id="exact_buffer_2h",
        snapshot_offset=timedelta(hours=2),
    )

    # Tampered records bypassing __post_init__ checks via object.__setattr__.
    rec_after_end = _make_record(market_id="after_end")
    object.__setattr__(
        rec_after_end,
        "snapshot_ts_utc",
        rec_after_end.end_time_utc + timedelta(minutes=5),
    )

    rec_tau_mismatch = _make_record(market_id="tau_mismatch", snapshot_offset=timedelta(days=2))
    object.__setattr__(rec_tau_mismatch, "tau_days", Decimal("2.500000"))

    rec_bad_outcome = _make_record(market_id="bad_outcome")
    object.__setattr__(rec_bad_outcome, "outcome_y", 2)

    rec_bool_outcome = _make_record(market_id="bool_outcome")
    object.__setattr__(rec_bool_outcome, "outcome_y", True)

    rec_naive_ts = _make_record(market_id="naive_ts")
    object.__setattr__(rec_naive_ts, "snapshot_ts_utc", datetime(2026, 9, 25, 12, 0, 0))

    rec_bad_log_tau = _make_record(market_id="bad_log_tau")
    object.__setattr__(rec_bad_log_tau, "log1p_tau", math.nan)

    kept, report = apply_backfill_guards(
        [
            rec_inside_buffer,
            rec_exact_buffer,
            rec_after_end,
            rec_tau_mismatch,
            rec_bad_outcome,
            rec_bool_outcome,
            rec_naive_ts,
            rec_bad_log_tau,
        ],
        perimeter,
    )

    assert [r.market_id for r in kept] == ["exact_buffer_2h"]
    assert report.dropped_by_reason == {
        REASON_ORACLE_DELAY_OR_NON_POSITIVE_TAU: 5,
        REASON_INVALID_OUTCOME: 2,
    }

    # Shifting Kalshi settlement_ts by +15 days does NOT alter tau_days or guard outcome.
    base_kalshi_payload: dict[str, Any] = {
        "ticker": "KXCPI-26SEP-T30",
        "event_ticker": "KXCPI-26SEP",
        "title": "CPI above 3.0%?",
        "category": "Economics",
        "status": "settled",
        "market_type": "binary",
        "result": "yes",
        "open_time": "2026-08-01T00:00:00Z",
        "close_time": "2026-09-30T12:00:00Z",
        "settlement_ts": "2026-09-30T13:00:00Z",
    }
    shifted_kalshi_payload = dict(base_kalshi_payload)
    shifted_kalshi_payload["settlement_ts"] = "2026-10-15T13:00:00Z"

    mkt_base = parse_kalshi_resolved_market(base_kalshi_payload)
    mkt_shifted = parse_kalshi_resolved_market(shifted_kalshi_payload)
    assert mkt_base is not None and mkt_shifted is not None
    assert mkt_base.metadata.end_time_utc == mkt_shifted.metadata.end_time_utc

    t_base = sample_variable_tau_snapshot_ts(mkt_base, perimeter)
    t_shifted = sample_variable_tau_snapshot_ts(mkt_shifted, perimeter)
    assert t_base is not None and t_base == t_shifted
    assert mkt_base.metadata.end_time_utc is not None
    assert mkt_shifted.metadata.end_time_utc is not None

    tau_base, log_base = compute_tau_metrics(t_base, mkt_base.metadata.end_time_utc)
    tau_shifted, log_shifted = compute_tau_metrics(t_shifted, mkt_shifted.metadata.end_time_utc)
    assert tau_base == tau_shifted
    assert log_base == log_shifted

    rec_base = _make_record(
        venue="kalshi",
        market_id=mkt_base.metadata.market_id,
        end_time_utc=mkt_base.metadata.end_time_utc,
        snapshot_offset=mkt_base.metadata.end_time_utc - t_base,
    )
    rec_shifted = _make_record(
        venue="kalshi",
        market_id=mkt_shifted.metadata.market_id,
        end_time_utc=mkt_shifted.metadata.end_time_utc,
        snapshot_offset=mkt_shifted.metadata.end_time_utc - t_shifted,
    )
    kept_a, report_a = apply_backfill_guards([rec_base], perimeter)
    kept_b, report_b = apply_backfill_guards([rec_shifted], perimeter)
    assert kept_a == kept_b
    assert report_a == report_b


# ---------------------------------------------------------------------------
# 5. tau < 1d acceptance, all 5 buckets, sorting, and truncated_volume_count
# ---------------------------------------------------------------------------


def test_short_tau_lt_1d_acceptance_and_bucket_classification() -> None:
    """Accepts tau_days = 0.25 (6h, outside 2h buffer) and populates all 5 tau buckets."""
    perimeter = _make_perimeter(pre_resolution_buffer_hours=2)

    rec_lt_1d = _make_record(
        venue="polymarket",
        market_id="m_lt_1d",
        end_time_utc=datetime(2026, 9, 10, 12, 0, 0, tzinfo=UTC),
        snapshot_offset=timedelta(hours=6),  # tau_days == 0.25
        trades_truncated=True,
    )
    rec_1_3d = _make_record(
        venue="polymarket",
        market_id="m_1_3d",
        end_time_utc=datetime(2026, 9, 5, 12, 0, 0, tzinfo=UTC),
        snapshot_offset=timedelta(days=2),
    )
    rec_3_7d = _make_record(
        venue="kalshi",
        market_id="m_3_7d",
        snapshot_offset=timedelta(days=5),
    )
    rec_7_30d = _make_record(
        venue="kalshi",
        market_id="m_7_30d",
        snapshot_offset=timedelta(days=15),
    )
    rec_gt_30d = _make_record(
        venue="polymarket",
        market_id="m_gt_30d",
        end_time_utc=datetime(2026, 9, 20, 12, 0, 0, tzinfo=UTC),
        snapshot_offset=timedelta(days=45),
    )

    assert rec_lt_1d.tau_days == Decimal("0.250000")
    assert math.isfinite(rec_lt_1d.log1p_tau) and rec_lt_1d.log1p_tau > 0.0

    # Pass unsorted to verify deterministic sorting by (venue, end_time_utc, market_id).
    kept, report = apply_backfill_guards(
        [rec_gt_30d, rec_lt_1d, rec_7_30d, rec_1_3d, rec_3_7d],
        perimeter,
    )

    assert [(r.venue, r.market_id) for r in kept] == [
        ("kalshi", "m_3_7d"),
        ("kalshi", "m_7_30d"),
        ("polymarket", "m_1_3d"),
        ("polymarket", "m_lt_1d"),
        ("polymarket", "m_gt_30d"),
    ]
    assert report.input_count == 5
    assert report.kept_count == 5
    assert report.dropped_by_reason == {}
    assert report.kept_by_venue == {"kalshi": 2, "polymarket": 3}
    assert tuple(report.tau_bucket_counts.keys()) == TAU_BUCKET_ORDER
    assert report.tau_bucket_counts == {
        "<1d": 1,
        "1-3d": 1,
        "3-7d": 1,
        "7-30d": 1,
        ">30d": 1,
    }
    assert report.short_tau_lt_1d_count == 1
    assert report.truncated_volume_count == 1

    # Boundary tests for classify_tau_bucket.
    assert classify_tau_bucket(Decimal("0.999999")) == "<1d"
    assert classify_tau_bucket(Decimal("1.0")) == "1-3d"
    assert classify_tau_bucket(Decimal("3.0")) == "3-7d"
    assert classify_tau_bucket(Decimal("7.0")) == "7-30d"
    assert classify_tau_bucket(Decimal("30.0")) == "7-30d"
    assert classify_tau_bucket(Decimal("30.000001")) == ">30d"
    with pytest.raises(ValueError, match="tau_days"):
        classify_tau_bucket(Decimal("0"))


# ---------------------------------------------------------------------------
# 6. assert_no_leakage_columns()
# ---------------------------------------------------------------------------


def test_assert_no_leakage_columns_blocks_forbidden_columns_and_duplicates() -> None:
    """Blocks every FORBIDDEN_LEAKAGE_COLUMNS name (case-insensitive) and duplicate rows."""
    clean_records = [
        _make_record(venue="polymarket", market_id="0xclean_1"),
        _make_record(venue="kalshi", market_id="KXCPI-CLEAN-1"),
    ]
    clean_frame = historical_records_to_frame(clean_records)
    assert_no_leakage_columns(clean_frame)

    assert {"settlement_ts", "settlement_ts_utc"}.issubset(FORBIDDEN_LEAKAGE_COLUMNS)
    for forbidden_col in sorted(FORBIDDEN_LEAKAGE_COLUMNS):
        leaky_frame = clean_frame.with_columns(pl.lit(123.0).alias(forbidden_col))
        with pytest.raises(ValueError, match="Forbidden anti-leakage column"):
            assert_no_leakage_columns(leaky_frame)

    upper_leaky = clean_frame.with_columns(pl.lit(999.0).alias("GAMMA_VOLUME"))
    with pytest.raises(ValueError, match="GAMMA_VOLUME"):
        assert_no_leakage_columns(upper_leaky)

    upper_settlement = clean_frame.with_columns(
        pl.lit("2026-10-01T00:00:00Z").alias("SETTLEMENT_TS")
    )
    with pytest.raises(ValueError, match="SETTLEMENT_TS"):
        assert_no_leakage_columns(upper_settlement)

    dup_frame = pl.concat([clean_frame, clean_frame.head(1)])
    with pytest.raises(ValueError, match="duplicate"):
        assert_no_leakage_columns(dup_frame)

    null_key_frame = pl.DataFrame({"venue": ["polymarket"], "market_id": [None]})
    with pytest.raises(ValueError, match="null"):
        assert_no_leakage_columns(null_key_frame)

    missing_key_frame = pl.DataFrame({"venue": ["polymarket"]})
    with pytest.raises(ValueError, match="market_id"):
        assert_no_leakage_columns(missing_key_frame)
