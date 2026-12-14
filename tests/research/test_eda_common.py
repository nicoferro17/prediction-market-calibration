"""Offline unit tests for research/eda_common.py."""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pm_quant.ingest.historical_schema import (
    HistoricalSnapshotRecord,
    write_historical_parquet,
)
from pm_quant.ingest.schemas import Venue

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.eda_common import (  # noqa: E402
    ContractStructure,
    PowerAssessment,
    assess_power,
    assign_venue_volume_tertiles,
    classify_contract_structure,
    collapse_small_categories,
    collapse_tau_bucket,
    enrich_venue_eda_frame,
    load_venue_eda_frame,
    map_canonical_category,
    validate_venue_eda_frame,
)


def _make_record(
    *,
    venue: Venue = "kalshi",
    market_id: str = "mkt_001",
    event_id: str | None = "evt_001",
    category: str | None = "KXNFLGAME",
    fee_type: str | None = None,
    is_yes_no: bool = True,
    neg_risk: bool | None = None,
    tau_hours: float = 48.0,
    p_mkt: str = "0.550000",
    vol_usd_le_t: str = "2500.00",
    outcome_y: Any = 1,
    hist_yes_bid: str | None = "0.540000",
    hist_yes_ask: str | None = "0.560000",
) -> HistoricalSnapshotRecord:
    end_ts = datetime(2026, 10, 15, 12, 0, 0, tzinfo=UTC)
    snap_ts = end_ts - timedelta(hours=tau_hours)
    tau_dec = Decimal(f"{tau_hours / 24.0:.6f}")
    return HistoricalSnapshotRecord(
        venue=venue,
        market_id=market_id,
        token_id="tok_001" if venue == "polymarket" else None,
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
        p_mkt=Decimal(p_mkt),
        vol_usd_le_t=Decimal(vol_usd_le_t),
        vol_contracts_le_t=Decimal("5000.00") if venue == "kalshi" else None,
        vol_unit="usd" if venue == "polymarket" else "contracts_notional",
        trade_count_le_t=25,
        trades_truncated=False,
        price_source="candlestick" if venue == "kalshi" else "clob_midpoint",
        outcome_y=outcome_y,
        fee_type=fee_type,
        hist_yes_bid=Decimal(hist_yes_bid) if hist_yes_bid is not None else None,
        hist_yes_ask=Decimal(hist_yes_ask) if hist_yes_ask is not None else None,
    )


def _write_venue_parquet(
    data_dir: Path,
    venue: Venue,
    records: list[HistoricalSnapshotRecord],
) -> Path:
    path = data_dir / f"{venue}_v1.parquet"
    return write_historical_parquet(records, path)


def test_load_venue_eda_frame_drops_hist_bid_ask_columns(tmp_path: Path) -> None:
    records = [
        _make_record(
            venue="kalshi",
            market_id=f"KXNFLGAME-{idx}",
            hist_yes_bid="0.490000",
            hist_yes_ask="0.510000",
        )
        for idx in range(6)
    ]
    _write_venue_parquet(tmp_path, "kalshi", records)

    frame = load_venue_eda_frame("kalshi", tmp_path, download_hf=False)

    assert frame.height == 6
    assert "hist_yes_bid" not in frame.columns
    assert "hist_yes_ask" not in frame.columns
    assert frame["venue"].unique().to_list() == ["kalshi"]


@pytest.mark.parametrize(
    "forbidden_col",
    [
        "gamma_volume",
        "volume",
        "volume_final",
        "liquidity",
        "settlement_ts_utc",
        "future_spread",
    ],
)
def test_load_venue_eda_frame_rejects_forbidden_leakage_columns(
    tmp_path: Path,
    forbidden_col: str,
) -> None:
    records = [_make_record(venue="polymarket", market_id="pm_1", category="politics")]
    parquet_path = _write_venue_parquet(tmp_path, "polymarket", records)
    df = pl.read_parquet(parquet_path).with_columns(pl.lit(123.45).alias(forbidden_col))
    df.write_parquet(parquet_path)

    with pytest.raises(ValueError, match="Forbidden anti-leakage column"):
        load_venue_eda_frame("polymarket", tmp_path, download_hf=False)


def test_validate_venue_eda_frame_enforces_hard_invariants(tmp_path: Path) -> None:
    records = [_make_record(venue="kalshi", market_id="k_1")]
    parquet_path = _write_venue_parquet(tmp_path, "kalshi", records)
    base_df = pl.read_parquet(parquet_path)

    # Wrong venue
    with pytest.raises(ValueError, match="Expected strictly single venue"):
        validate_venue_eda_frame(base_df, "polymarket")

    # Buffer < 2h (only 1h before end_time_utc)
    bad_buffer = base_df.with_columns(
        (pl.col("end_time_utc") - pl.duration(hours=1)).alias("snapshot_ts_utc")
    )
    with pytest.raises(ValueError, match="pre-resolution buffer"):
        validate_venue_eda_frame(bad_buffer, "kalshi")

    # Volume < 1000
    bad_vol = base_df.with_columns(pl.lit(Decimal("999.99")).alias("vol_usd_le_t"))
    with pytest.raises(ValueError, match="vol_usd_le_t"):
        validate_venue_eda_frame(bad_vol, "kalshi")

    # Price out of [0.01, 0.99]
    bad_price = base_df.with_columns(pl.lit(Decimal("0.995000")).alias("p_mkt"))
    with pytest.raises(ValueError, match="p_mkt outside"):
        validate_venue_eda_frame(bad_price, "kalshi")

    # Non-binary outcome_y
    bad_y = base_df.with_columns(pl.lit(2, dtype=pl.UInt8).alias("outcome_y"))
    with pytest.raises(ValueError, match="non-binary outcome_y"):
        validate_venue_eda_frame(bad_y, "kalshi")


def test_validate_venue_eda_frame_rejects_non_utc_nan_inf_and_tau_mismatch(tmp_path: Path) -> None:
    records = [_make_record(venue="kalshi", market_id="k_1", tau_hours=48.0)]
    parquet_path = _write_venue_parquet(tmp_path, "kalshi", records)
    base_df = pl.read_parquet(parquet_path)

    # Naive timestamp (time_zone=None)
    naive_df = base_df.with_columns(pl.col("snapshot_ts_utc").dt.replace_time_zone(None))
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        validate_venue_eda_frame(naive_df, "kalshi")

    # Non-UTC timezone
    ny_df = base_df.with_columns(pl.col("end_time_utc").dt.replace_time_zone("America/New_York"))
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        validate_venue_eda_frame(ny_df, "kalshi")

    # NaN / +Inf in tau_days and vol_usd_le_t
    nan_tau = base_df.with_columns(pl.lit(float("nan")).alias("tau_days"))
    with pytest.raises(ValueError, match="non-finite tau_days"):
        validate_venue_eda_frame(nan_tau, "kalshi")

    inf_vol = base_df.with_columns(pl.lit(float("inf")).alias("vol_usd_le_t"))
    with pytest.raises(ValueError, match="non-finite vol_usd_le_t"):
        validate_venue_eda_frame(inf_vol, "kalshi")

    nan_p = base_df.with_columns(pl.lit(float("nan")).alias("p_mkt"))
    with pytest.raises(ValueError, match="non-finite p_mkt"):
        validate_venue_eda_frame(nan_p, "kalshi")

    # Inconsistent tau_days vs (end_time_utc - snapshot_ts_utc)
    bad_tau = base_df.with_columns(pl.lit(Decimal("5.000000")).alias("tau_days"))
    with pytest.raises(ValueError, match="tau_days inconsistent"):
        validate_venue_eda_frame(bad_tau, "kalshi")

    # Null is_yes_no rejected in both validate and enrich
    null_yn = base_df.with_columns(pl.lit(None, dtype=pl.Boolean).alias("is_yes_no"))
    with pytest.raises(ValueError, match="is_yes_no"):
        validate_venue_eda_frame(null_yn, "kalshi")
    with pytest.raises(ValueError, match="is_yes_no"):
        enrich_venue_eda_frame(null_yn)

    # Missing downstream required column
    no_trunc = base_df.drop("trades_truncated")
    with pytest.raises(ValueError, match="trades_truncated"):
        validate_venue_eda_frame(no_trunc, "kalshi")


def test_assign_venue_volume_tertiles_rejects_multi_venue_and_non_finite() -> None:
    mixed = pl.DataFrame(
        {
            "venue": ["polymarket", "kalshi", "polymarket"],
            "vol_usd_le_t": [1500.0, 2500.0, 5000.0],
        }
    )
    with pytest.raises(ValueError, match="strictly 1 venue"):
        assign_venue_volume_tertiles(mixed)

    non_finite = pl.DataFrame(
        {
            "venue": ["polymarket", "polymarket"],
            "vol_usd_le_t": [1500.0, float("nan")],
        }
    )
    with pytest.raises(ValueError, match="non-finite"):
        assign_venue_volume_tertiles(non_finite)


def test_assign_venue_volume_tertiles_single_venue() -> None:
    single = pl.DataFrame(
        {
            "venue": ["polymarket"] * 9,
            "vol_usd_le_t": [
                1000.0,
                1200.0,
                1500.0,
                3000.0,
                4000.0,
                5000.0,
                10000.0,
                20000.0,
                50000.0,
            ],
        }
    )
    out = assign_venue_volume_tertiles(single)
    tiers = out["vol_tier"].to_list()
    assert tiers == [
        "low_vol",
        "low_vol",
        "low_vol",
        "mid_vol",
        "mid_vol",
        "mid_vol",
        "high_vol",
        "high_vol",
        "high_vol",
    ]


@pytest.mark.parametrize(
    ("venue", "category", "fee_type", "expected"),
    [
        # Kalshi series tickers
        ("kalshi", "KXNFLGAME", None, "sports"),
        ("kalshi", "KXNBAGAME", None, "sports"),
        ("kalshi", "KXMLBGAME", None, "sports"),
        ("kalshi", "KXNHLGAME", None, "sports"),
        ("kalshi", "KXDOTA2GAME", None, "sports"),
        ("kalshi", "KXEUROLEAGUESPREAD", None, "sports"),
        ("kalshi", "KXITFWMATCH", None, "sports"),
        ("kalshi", "KXPAYROLLS", None, "economics"),
        ("kalshi", "KXCPI", None, "economics"),
        ("kalshi", "KXGDP", None, "economics"),
        ("kalshi", "KXFED", None, "economics"),
        ("kalshi", "KXHIGHNY", None, "weather"),
        ("kalshi", "KXLOWTCHI", None, "weather"),
        ("kalshi", "KXWTI", None, "finance"),
        ("kalshi", "KXINX", None, "finance"),
        ("kalshi", "KXNASDAQ100", None, "finance"),
        ("kalshi", "KXUNKNOWN", None, "other"),
        ("kalshi", None, None, "other"),
        # Polymarket explicit category takes precedence
        ("polymarket", "Politics", "sports_fees", "politics"),
        ("polymarket", "  Crypto ", None, "crypto"),
        # Polymarket deterministic fee_type fallback
        ("polymarket", None, "politics_fees", "politics"),
        ("polymarket", "", "sports_fees_v2", "sports"),
        ("polymarket", None, "economics_fees", "economics"),
        ("polymarket", None, "culture_fees", "culture"),
        ("polymarket", None, "tech_fees", "tech"),
        ("polymarket", None, "crypto_fees_15m", "crypto"),
        ("polymarket", None, "finance_std", "finance"),
        ("polymarket", None, "weather_market", "weather"),
        ("polymarket", None, "unknown_fee", "other"),
        ("polymarket", None, None, "other"),
    ],
)
def test_map_canonical_category_deterministic(
    venue: Venue,
    category: str | None,
    fee_type: str | None,
    expected: str,
) -> None:
    assert map_canonical_category(venue, category, fee_type) == expected


def test_collapse_small_categories_threshold() -> None:
    raw = pl.Series("cat", ["sports"] * 15 + ["economics"] * 14 + ["weather"] * 3)
    collapsed = collapse_small_categories(raw, min_n=15)
    counts = dict(collapsed.value_counts().iter_rows())
    assert counts == {"sports": 15, "other_categories": 17}


def test_classify_contract_structure() -> None:
    assert classify_contract_structure("polymarket", True, "politics", True) == ContractStructure(
        yes_no_flag="yes_no",
        structural_subclass="neg_risk_bracket",
    )
    assert classify_contract_structure("polymarket", False, "sports", False) == ContractStructure(
        yes_no_flag="symmetric_non_yes_no",
        structural_subclass="standalone_binary",
    )
    assert classify_contract_structure("kalshi", True, "KXNFLGAME", None) == ContractStructure(
        yes_no_flag="yes_no",
        structural_subclass="sports_head_to_head",
    )
    assert classify_contract_structure("kalshi", True, "KXITFWMATCH", None) == ContractStructure(
        yes_no_flag="yes_no",
        structural_subclass="sports_head_to_head",
    )
    assert classify_contract_structure("kalshi", True, "KXCPI", None) == ContractStructure(
        yes_no_flag="yes_no",
        structural_subclass="threshold_or_bracket",
    )
    assert classify_contract_structure(
        "kalshi", True, "KXEUROLEAGUESPREAD", None
    ) == ContractStructure(
        yes_no_flag="yes_no",
        structural_subclass="threshold_or_bracket",
    )


@pytest.mark.parametrize(
    ("n_obs", "n_clusters", "expected_status"),
    [
        (0, 0, "insufficient"),
        (14, 14, "insufficient"),
        (25, 9, "insufficient"),
        (15, 10, "low_power"),
        (29, 29, "low_power"),
        (50, 19, "low_power"),
        (30, 20, "ok"),
        (120, 80, "ok"),
    ],
)
def test_power_assessment_thresholds(
    n_obs: int,
    n_clusters: int,
    expected_status: str,
) -> None:
    res = assess_power(n_obs, n_clusters)
    assert isinstance(res, PowerAssessment)
    assert res.status == expected_status
    expected_ratio = float(n_obs) / float(n_clusters) if n_clusters > 0 else 0.0
    assert res.cluster_ratio == pytest.approx(expected_ratio)


def test_collapse_tau_bucket_and_enrich_frame(tmp_path: Path) -> None:
    assert collapse_tau_bucket("<1d") == "<1d"
    assert collapse_tau_bucket("1-3d") == "1-3d"
    assert collapse_tau_bucket("3-7d") == "3-7d"
    assert collapse_tau_bucket("7-30d") == ">=7d"
    assert collapse_tau_bucket(">30d") == ">=7d"

    records = [
        _make_record(
            venue="polymarket",
            market_id=f"pm_{i}",
            event_id=f"evt_{i // 2}",
            category=None,
            fee_type="sports_fees",
            is_yes_no=(i % 2 == 0),
            neg_risk=(i % 3 == 0),
            tau_hours=float([6, 36, 120, 240, 900][i % 5]),
            vol_usd_le_t=f"{1500 + i * 500}.00",
        )
        for i in range(6)
    ]
    _write_venue_parquet(tmp_path, "polymarket", records)
    clean = load_venue_eda_frame("polymarket", tmp_path, download_hf=False)
    enriched = enrich_venue_eda_frame(clean, min_category_n=3)

    assert enriched["canonical_category"].unique().to_list() == ["sports"]
    assert set(enriched["vol_tier"].to_list()) == {"low_vol", "mid_vol", "high_vol"}
    assert set(enriched["tau_bucket_collapsed"].to_list()) == {"<1d", "1-3d", "3-7d", ">=7d"}
    assert "hist_yes_bid" not in enriched.columns
    assert "hist_yes_ask" not in enriched.columns
