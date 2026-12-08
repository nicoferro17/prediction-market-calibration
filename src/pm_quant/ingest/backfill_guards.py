"""Pure methodological anti-leakage guards and audit reporting for historical backfills.

Zero-I/O post-processing filters applied downstream of venue backfill fetchers
(Polymarket and Kalshi) before atomic Zstandard Parquet persistence. Every
record entering the calibration dataset must satisfy:

1. **Strict 1-row-per-market uniqueness**: ``(venue, market_id)`` must be unique
   so binary outcomes ``y_i`` are never duplicated in the calibration likelihood.
2. **Valid binary outcome**: ``outcome_y in {0, 1}``.
3. **Anti-oracle delay & causal positive tau**: ``snapshot_ts_utc`` precedes
   ``end_time_utc`` by at least ``perimeter.pre_resolution_buffer_hours`` and
   ``tau_days > 0`` matches ``(end_time_utc - snapshot_ts_utc) / 86400`` within
   ``1e-4`` days (with finite ``log1p_tau > 0``).
4. **Probability bounds**: ``perimeter.min_price <= p_mkt <= perimeter.max_price``
   (default ``[0.01, 0.99]``) to keep ``logit(p_mkt)`` well-conditioned.
5. **Point-in-time liquidity**: ``vol_usd_le_t >= perimeter.min_vol_usd``
   (default ``1000`` USD), computed exclusively from trades/candlesticks ``<= t_i``.
6. **Zero forbidden leakage columns**: DataFrames must never contain lifetime
   volume, liquidity, settlement time, or future spread columns.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Final, Literal

import polars as pl

from pm_quant.ingest.historical_schema import BackfillPerimeter, HistoricalSnapshotRecord

FORBIDDEN_LEAKAGE_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "gamma_volume",
        "volume",
        "volume_final",
        "volume24hr",
        "liquidity",
        "resolved_time",
        "uma_resolution_time",
        "settlement_ts",
        "settlement_ts_utc",
        "future_spread",
    }
)
TAU_BUCKET_ORDER: Final[tuple[str, ...]] = ("<1d", "1-3d", "3-7d", "7-30d", ">30d")
TAU_CONSISTENCY_TOLERANCE: Final[Decimal] = Decimal("0.0001")

REASON_INVALID_OUTCOME: Final[str] = "invalid_outcome"
REASON_ORACLE_DELAY_OR_NON_POSITIVE_TAU: Final[str] = "oracle_delay_or_non_positive_tau"
REASON_PRICE_OUT_OF_BOUNDS: Final[str] = "price_out_of_bounds"
REASON_INSUFFICIENT_POINT_IN_TIME_VOLUME: Final[str] = "insufficient_point_in_time_volume"
REASON_DUPLICATE_MARKET: Final[str] = "duplicate_market"

_SECONDS_PER_DAY: Final[int] = 86_400
_MICROSECONDS_PER_DAY: Final[Decimal] = Decimal("86400000000")
_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_THREE: Final[Decimal] = Decimal("3")
_SEVEN: Final[Decimal] = Decimal("7")
_THIRTY: Final[Decimal] = Decimal("30")


def classify_tau_bucket(tau_days: Decimal) -> str:
    """Classify a positive finite ``tau_days`` into one of the 5 standard tau buckets."""
    if not isinstance(tau_days, Decimal) or not tau_days.is_finite() or tau_days <= _ZERO:
        raise ValueError(f"tau_days must be a finite positive Decimal, got {tau_days!r}")
    if tau_days < _ONE:
        return "<1d"
    if tau_days < _THREE:
        return "1-3d"
    if tau_days < _SEVEN:
        return "3-7d"
    if tau_days <= _THIRTY:
        return "7-30d"
    return ">30d"


@dataclass(frozen=True, slots=True)
class BackfillAuditReport:
    """Immutable summary of pure methodological guards applied to backfill records."""

    input_count: int
    kept_count: int
    dropped_by_reason: Mapping[str, int]
    kept_by_venue: Mapping[str, int]
    tau_bucket_counts: Mapping[str, int]
    short_tau_lt_1d_count: int
    truncated_volume_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.dropped_by_reason, MappingProxyType):
            object.__setattr__(
                self, "dropped_by_reason", MappingProxyType(dict(self.dropped_by_reason))
            )
        if not isinstance(self.kept_by_venue, MappingProxyType):
            object.__setattr__(self, "kept_by_venue", MappingProxyType(dict(self.kept_by_venue)))
        if not isinstance(self.tau_bucket_counts, MappingProxyType):
            object.__setattr__(
                self, "tau_bucket_counts", MappingProxyType(dict(self.tau_bucket_counts))
            )


def _passes_oracle_delay_and_tau(
    rec: HistoricalSnapshotRecord,
    buffer: timedelta,
) -> bool:
    snap = rec.snapshot_ts_utc
    end = rec.end_time_utc
    if not isinstance(snap, datetime) or not isinstance(end, datetime):
        return False
    if snap.tzinfo is None or snap.utcoffset() is None:
        return False
    if end.tzinfo is None or end.utcoffset() is None:
        return False

    snap_utc = snap.astimezone(UTC)
    end_utc = end.astimezone(UTC)
    if snap_utc > end_utc - buffer:
        return False

    delta = end_utc - snap_utc
    delta_us = (delta.days * _SECONDS_PER_DAY + delta.seconds) * 1_000_000 + delta.microseconds
    if delta_us <= 0:
        return False

    if not isinstance(rec.tau_days, Decimal) or not rec.tau_days.is_finite():
        return False
    if rec.tau_days <= _ZERO:
        return False

    expected_tau = Decimal(delta_us) / _MICROSECONDS_PER_DAY
    if abs(rec.tau_days - expected_tau) > TAU_CONSISTENCY_TOLERANCE:
        return False

    if (
        isinstance(rec.log1p_tau, bool)
        or not isinstance(rec.log1p_tau, int | float)
        or not math.isfinite(rec.log1p_tau)
        or rec.log1p_tau <= 0.0
    ):
        return False

    return True


def apply_backfill_guards(
    records: Sequence[HistoricalSnapshotRecord],
    perimeter: BackfillPerimeter,
    *,
    on_duplicate: Literal["raise", "drop"] = "raise",
) -> tuple[list[HistoricalSnapshotRecord], BackfillAuditReport]:
    """Validate, filter, and deterministically order historical backfill records.

    Enforces strict ``(venue, market_id)`` uniqueness first, applies the four
    point-in-time calibration guards in deterministic order, sorts kept rows by
    ``(venue, end_time_utc, market_id)``, and returns ``(kept, report)``.
    """
    if on_duplicate not in ("raise", "drop"):
        raise ValueError(f"on_duplicate must be 'raise' or 'drop', got {on_duplicate!r}")

    buffer = timedelta(hours=perimeter.pre_resolution_buffer_hours)
    seen_keys: set[tuple[str, str]] = set()
    dropped_by_reason: dict[str, int] = {}
    kept_by_venue: dict[str, int] = {}
    tau_bucket_counts: dict[str, int] = {bucket: 0 for bucket in TAU_BUCKET_ORDER}
    kept: list[HistoricalSnapshotRecord] = []
    truncated_volume_count = 0

    def _record_drop(reason: str) -> None:
        dropped_by_reason[reason] = dropped_by_reason.get(reason, 0) + 1

    for rec in records:
        key = (rec.venue, rec.market_id)
        if key in seen_keys:
            if on_duplicate == "raise":
                raise ValueError(f"Duplicate historical snapshot key (venue, market_id): {key!r}")
            _record_drop(REASON_DUPLICATE_MARKET)
            continue
        seen_keys.add(key)

        # 1) invalid_outcome
        if (
            isinstance(rec.outcome_y, bool)
            or not isinstance(rec.outcome_y, int)
            or rec.outcome_y not in (0, 1)
        ):
            _record_drop(REASON_INVALID_OUTCOME)
            continue

        # 2) oracle_delay_or_non_positive_tau
        if not _passes_oracle_delay_and_tau(rec, buffer):
            _record_drop(REASON_ORACLE_DELAY_OR_NON_POSITIVE_TAU)
            continue

        # 3) price_out_of_bounds
        if (
            not isinstance(rec.p_mkt, Decimal)
            or not rec.p_mkt.is_finite()
            or rec.p_mkt < perimeter.min_price
            or rec.p_mkt > perimeter.max_price
        ):
            _record_drop(REASON_PRICE_OUT_OF_BOUNDS)
            continue

        # 4) insufficient_point_in_time_volume
        if (
            not isinstance(rec.vol_usd_le_t, Decimal)
            or not rec.vol_usd_le_t.is_finite()
            or rec.vol_usd_le_t < perimeter.min_vol_usd
        ):
            _record_drop(REASON_INSUFFICIENT_POINT_IN_TIME_VOLUME)
            continue

        kept.append(rec)
        kept_by_venue[rec.venue] = kept_by_venue.get(rec.venue, 0) + 1
        bucket = classify_tau_bucket(rec.tau_days)
        tau_bucket_counts[bucket] += 1
        if rec.trades_truncated:
            truncated_volume_count += 1

    kept.sort(key=lambda rec: (rec.venue, rec.end_time_utc.astimezone(UTC), rec.market_id))

    report = BackfillAuditReport(
        input_count=len(records),
        kept_count=len(kept),
        dropped_by_reason=dropped_by_reason,
        kept_by_venue=dict(sorted(kept_by_venue.items())),
        tau_bucket_counts=tau_bucket_counts,
        short_tau_lt_1d_count=tau_bucket_counts["<1d"],
        truncated_volume_count=truncated_volume_count,
    )
    return kept, report


def assert_no_leakage_columns(frame: pl.DataFrame) -> None:
    """Raise ``ValueError`` if ``frame`` contains forbidden leakage columns or duplicate keys."""
    forbidden_present = sorted(
        col for col in frame.columns if col.strip().lower() in FORBIDDEN_LEAKAGE_COLUMNS
    )
    if forbidden_present:
        raise ValueError(
            f"Forbidden anti-leakage column(s) found in historical frame: {forbidden_present}"
        )

    if "venue" not in frame.columns or "market_id" not in frame.columns:
        raise ValueError("Historical frame must contain 'venue' and 'market_id' columns")

    if frame["venue"].null_count() > 0 or frame["market_id"].null_count() > 0:
        raise ValueError("Historical frame contains null values in ('venue', 'market_id') keys")

    if frame.height > 0:
        unique_keys = frame.select(["venue", "market_id"]).n_unique()
        if unique_keys < frame.height:
            raise ValueError(
                f"Historical frame contains {frame.height - unique_keys} duplicate "
                "(venue, market_id) row(s)"
            )
