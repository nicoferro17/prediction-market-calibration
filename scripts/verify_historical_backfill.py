"""DuckDB-backed 8-invariant verifier for historical point-in-time Parquet files.

Reads one or more historical backfill Parquet files via DuckDB
``read_parquet(..., union_by_name=true)`` and checks eight hard invariants:

  (a) ``schema_version == 'v1'`` on 100% of rows (with at least 1 row).
  (b) Zero nulls and zero duplicates on ``(venue, market_id)`` (1 row/market).
  (c) 100% of rows satisfy ``vol_usd_le_t >= min_vol_usd`` (default ``1000``).
  (d) 100% of rows satisfy ``min_price <= p_mkt <= max_price`` (default ``[0.01, 0.99]``).
  (e) 100% of rows satisfy ``tau_days > 0`` and ``snapshot_ts_utc < end_time_utc``.
  (f) Presence of rows with ``0 < tau_days < 1`` (``tau < 1d`` coverage), unless
      explicitly waived with ``--allow-no-short-tau`` for minimal test fixtures.
  (g) 100% of rows have ``outcome_y IN (0, 1)`` and zero forbidden leakage
      columns (``FORBIDDEN_LEAKAGE_COLUMNS``) are present.
  (h) Zero ``KXMVE*``/``KXMULTI*`` combo tickers and zero short-term 5m/15m
      crypto markets, plus summary breakdowns by venue, category, and ``tau``.

Run with:
    uv run python scripts/verify_historical_backfill.py "data/historical/*.parquet"
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Final, cast

import duckdb

from pm_quant.ingest.backfill_guards import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    TAU_BUCKET_ORDER,
    TAU_CONSISTENCY_TOLERANCE,
)
from pm_quant.ingest.historical_schema import (
    DEFAULT_MAX_PRICE,
    DEFAULT_MIN_PRICE,
    DEFAULT_MIN_VOL_USD,
    DEFAULT_PRE_RESOLUTION_BUFFER_HOURS,
)
from pm_quant.ingest.schemas import SCHEMA_VERSION, MarketMetadata, Venue
from pm_quant.ingest.universe import is_short_term_crypto

DEFAULT_HISTORICAL_GLOB: Final[str] = "data/historical/*.parquet"
_VALID_VENUES: Final[frozenset[str]] = frozenset({"polymarket", "kalshi"})
_MICROSECONDS_PER_HOUR: Final[int] = 3_600_000_000
_MICROSECONDS_PER_DAY_FLOAT: Final[float] = 86_400_000_000.0

_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "schema_version",
    "venue",
    "market_id",
    "event_id",
    "title",
    "category",
    "snapshot_ts_utc",
    "end_time_utc",
    "tau_days",
    "p_mkt",
    "vol_usd_le_t",
    "trades_truncated",
    "outcome_y",
)


@dataclass(frozen=True, slots=True)
class HistoricalVerificationReport:
    """Structured result of verifying historical calibration Parquet files."""

    matched_files: tuple[Path, ...]
    total_size_bytes: int
    total_rows: int
    rows_by_venue: dict[str, int]
    rows_by_category: dict[str, int]
    rows_by_tau_bucket: dict[str, int]
    short_tau_lt_1d_count: int
    truncated_volume_count: int
    checks: dict[str, bool]
    failures: tuple[str, ...]
    allow_no_short_tau: bool = False

    @property
    def ok(self) -> bool:
        """Return ``True`` if all 8 invariants passed with zero failures."""
        return len(self.failures) == 0


def resolve_parquet_inputs(patterns: Sequence[str | Path]) -> tuple[Path, ...]:
    """Expand one or more file paths or glob patterns into sorted unique Parquet paths."""
    resolved: dict[Path, None] = {}
    for raw in patterns:
        text = str(raw)
        if glob.has_magic(text):
            for match in sorted(glob.glob(text, recursive=True)):
                path = Path(match)
                if path.is_file():
                    resolved[path] = None
        else:
            path = Path(text)
            if path.is_file():
                resolved[path] = None
    return tuple(sorted(resolved.keys()))


def _is_crypto_short_term_row(
    *,
    venue: str | None,
    market_id: str | None,
    event_id: str | None,
    title: str | None,
    category: str | None,
) -> bool:
    """Check whether a historical row matches an excluded 5m/15m crypto contract."""
    normalized_venue: Venue = cast(
        Venue,
        venue if venue in _VALID_VENUES else "polymarket",
    )
    meta = MarketMetadata(
        venue=normalized_venue,
        market_id=market_id or "",
        event_id=event_id,
        title=title or "",
        category=category,
        outcomes=("Yes", "No"),
        is_yes_no=True,
        end_time_utc=None,
        status="closed" if normalized_venue == "polymarket" else "settled",
    )
    return is_short_term_crypto(meta)


def _parse_decimal_arg(raw: str) -> Decimal:
    try:
        dec = Decimal(raw.strip())
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"invalid decimal value {raw!r}") from exc
    if not dec.is_finite():
        raise argparse.ArgumentTypeError(f"decimal value must be finite, got {raw!r}")
    return dec


def _parse_positive_int_arg(raw: str) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"value must be >= 1, got {value}")
    return value


def verify_historical_backfill(
    parquet_inputs: str | Path | Sequence[str | Path],
    *,
    expected_schema_version: str = SCHEMA_VERSION,
    min_vol_usd: Decimal = DEFAULT_MIN_VOL_USD,
    min_price: Decimal = DEFAULT_MIN_PRICE,
    max_price: Decimal = DEFAULT_MAX_PRICE,
    pre_resolution_buffer_hours: int = DEFAULT_PRE_RESOLUTION_BUFFER_HOURS,
    allow_no_short_tau: bool = False,
) -> HistoricalVerificationReport:
    """Verify the 8 hard historical backfill invariants via DuckDB ``union_by_name=true``."""
    if isinstance(pre_resolution_buffer_hours, bool) or pre_resolution_buffer_hours < 1:
        raise ValueError(
            "pre_resolution_buffer_hours must be an integer >= 1, "
            f"got {pre_resolution_buffer_hours!r}"
        )

    patterns: tuple[str | Path, ...] = (
        (parquet_inputs,) if isinstance(parquet_inputs, str | Path) else tuple(parquet_inputs)
    )
    matched_files = resolve_parquet_inputs(patterns)
    if not matched_files:
        raise FileNotFoundError(
            f"No Parquet files matched input(s): {[str(item) for item in patterns]}"
        )

    total_size_bytes = sum(path.stat().st_size for path in matched_files)
    read_arg: str | list[str] = (
        str(patterns[0])
        if len(patterns) == 1 and glob.has_magic(str(patterns[0]))
        else [str(path) for path in matched_files]
    )

    failures: list[str] = []
    checks: dict[str, bool] = {
        "schema_version_v1": False,
        "no_duplicates": False,
        "min_point_in_time_volume": False,
        "price_in_bounds": False,
        "positive_tau_and_causal_ts": False,
        "short_tau_lt_1d_coverage": False,
        "valid_outcomes_and_no_leakage_columns": False,
        "no_excluded_markets": False,
    }

    with duckdb.connect(":memory:") as con:
        con.execute("SET TimeZone = 'UTC'")
        rel = con.sql(
            "SELECT * FROM read_parquet(?, union_by_name=true)",
            params=[read_arg],
        )
        raw_columns = list(rel.columns)
        forbidden_cols = sorted(
            col for col in raw_columns if col.strip().lower() in FORBIDDEN_LEAKAGE_COLUMNS
        )
        if forbidden_cols:
            failures.append(f"(g) Forbidden anti-leakage column(s) present: {forbidden_cols}.")

        column_set = set(raw_columns)
        missing_cols = [col for col in _REQUIRED_COLUMNS if col not in column_set]
        if missing_cols:
            failures.append(f"Missing required column(s): {missing_cols}.")
            return HistoricalVerificationReport(
                matched_files=matched_files,
                total_size_bytes=total_size_bytes,
                total_rows=0,
                rows_by_venue={},
                rows_by_category={},
                rows_by_tau_bucket={bucket: 0 for bucket in TAU_BUCKET_ORDER},
                short_tau_lt_1d_count=0,
                truncated_volume_count=0,
                checks=checks,
                failures=tuple(failures),
                allow_no_short_tau=allow_no_short_tau,
            )

        con.register("historical", rel)

        total_rows_row = con.execute("SELECT COUNT(*) FROM historical").fetchone()
        total_rows = int(total_rows_row[0]) if total_rows_row is not None else 0

        # (a) schema_version == expected_schema_version on 100% of rows (>= 1 row).
        bad_schema_row = con.execute(
            "SELECT COUNT(*) FROM historical WHERE schema_version IS NULL OR schema_version <> ?",
            [expected_schema_version],
        ).fetchone()
        bad_schema_count = int(bad_schema_row[0]) if bad_schema_row is not None else 0
        if total_rows == 0:
            failures.append("(a) Historical dataset is empty (0 rows).")
        elif bad_schema_count > 0:
            failures.append(
                f"(a) Found {bad_schema_count} row(s) with schema_version != "
                f"{expected_schema_version!r} (or NULL)."
            )
        else:
            checks["schema_version_v1"] = True

        # (b) Zero nulls and zero duplicates on (venue, market_id).
        null_key_row = con.execute(
            "SELECT COUNT(*) FROM historical WHERE venue IS NULL OR market_id IS NULL"
        ).fetchone()
        null_keys = int(null_key_row[0]) if null_key_row is not None else 0
        dup_row = con.execute(
            "SELECT COUNT(*) FROM ("
            "  SELECT venue, market_id FROM historical "
            "  WHERE venue IS NOT NULL AND market_id IS NOT NULL "
            "  GROUP BY venue, market_id HAVING COUNT(*) > 1"
            ")"
        ).fetchone()
        duplicate_keys = int(dup_row[0]) if dup_row is not None else 0
        if null_keys > 0:
            failures.append(f"(b) Found {null_keys} row(s) with NULL venue or market_id.")
        elif duplicate_keys > 0:
            failures.append(f"(b) Found {duplicate_keys} duplicate key(s) on (venue, market_id).")
        else:
            checks["no_duplicates"] = True

        # (c) 100% of rows satisfy vol_usd_le_t >= min_vol_usd.
        low_vol_row = con.execute(
            "SELECT COUNT(*) FROM historical "
            "WHERE vol_usd_le_t IS NULL OR vol_usd_le_t < CAST(? AS DECIMAL(38, 12))",
            [str(min_vol_usd)],
        ).fetchone()
        low_vol_count = int(low_vol_row[0]) if low_vol_row is not None else 0
        if total_rows > 0 and low_vol_count == 0:
            checks["min_point_in_time_volume"] = True
        elif low_vol_count > 0:
            failures.append(
                f"(c) Found {low_vol_count} row(s) with vol_usd_le_t < {min_vol_usd} (or NULL)."
            )

        # (d) 100% of rows satisfy min_price <= p_mkt <= max_price.
        bad_price_row = con.execute(
            "SELECT COUNT(*) FROM historical "
            "WHERE p_mkt IS NULL "
            "   OR p_mkt < CAST(? AS DECIMAL(38, 12)) "
            "   OR p_mkt > CAST(? AS DECIMAL(38, 12))",
            [str(min_price), str(max_price)],
        ).fetchone()
        bad_price_count = int(bad_price_row[0]) if bad_price_row is not None else 0
        if total_rows > 0 and bad_price_count == 0:
            checks["price_in_bounds"] = True
        elif bad_price_count > 0:
            failures.append(
                f"(d) Found {bad_price_count} row(s) with p_mkt outside "
                f"[{min_price}, {max_price}] (or NULL)."
            )

        # (e) 100% of rows satisfy tau_days > 0, snapshot_ts_utc <= end_time_utc - buffer,
        # and tau_days consistent with (end_time_utc - snapshot_ts_utc) / 86400.
        min_buffer_us = pre_resolution_buffer_hours * _MICROSECONDS_PER_HOUR
        bad_tau_row = con.execute(
            "SELECT COUNT(*) FROM historical "
            "WHERE tau_days IS NULL OR tau_days <= 0 "
            "   OR snapshot_ts_utc IS NULL OR end_time_utc IS NULL "
            "   OR snapshot_ts_utc >= end_time_utc "
            "   OR DATE_DIFF('microsecond', snapshot_ts_utc, end_time_utc) < ? "
            "   OR ABS(CAST(tau_days AS DOUBLE) - "
            "          (DATE_DIFF('microsecond', snapshot_ts_utc, end_time_utc) / ?)) > ?",
            [min_buffer_us, _MICROSECONDS_PER_DAY_FLOAT, float(TAU_CONSISTENCY_TOLERANCE)],
        ).fetchone()
        bad_tau_count = int(bad_tau_row[0]) if bad_tau_row is not None else 0
        if total_rows > 0 and bad_tau_count == 0:
            checks["positive_tau_and_causal_ts"] = True
        elif bad_tau_count > 0:
            failures.append(
                f"(e) Found {bad_tau_count} row(s) violating tau_days > 0, "
                f"{pre_resolution_buffer_hours}h anti-oracle buffer, or tau_days consistency."
            )

        # (f) Presence of tau < 1d rows (configurable via allow_no_short_tau).
        short_tau_row = con.execute(
            "SELECT COUNT(*) FROM historical "
            "WHERE tau_days IS NOT NULL AND tau_days > 0 AND tau_days < 1"
        ).fetchone()
        short_tau_lt_1d_count = int(short_tau_row[0]) if short_tau_row is not None else 0
        if short_tau_lt_1d_count >= 1 or allow_no_short_tau:
            checks["short_tau_lt_1d_coverage"] = True
        else:
            failures.append(
                "(f) Found 0 rows with 0 < tau_days < 1 (tau < 1d coverage missing; "
                "pass --allow-no-short-tau for minimal fixtures)."
            )

        # (g) 100% of rows have outcome_y IN (0, 1) and zero forbidden leakage columns.
        bad_outcome_row = con.execute(
            "SELECT COUNT(*) FROM historical WHERE outcome_y IS NULL OR outcome_y NOT IN (0, 1)"
        ).fetchone()
        bad_outcome_count = int(bad_outcome_row[0]) if bad_outcome_row is not None else 0
        if bad_outcome_count > 0:
            failures.append(f"(g) Found {bad_outcome_count} row(s) with invalid or NULL outcome_y.")
        if total_rows > 0 and bad_outcome_count == 0 and not forbidden_cols:
            checks["valid_outcomes_and_no_leakage_columns"] = True

        # (h) Zero KXMVE*/KXMULTI* combo tickers and zero short-term 5m/15m crypto markets.
        combo_row = con.execute(
            "SELECT COUNT(*) FROM historical "
            "WHERE UPPER(COALESCE(market_id, '')) LIKE 'KXMVE%' "
            "   OR UPPER(COALESCE(event_id, '')) LIKE 'KXMVE%' "
            "   OR UPPER(COALESCE(market_id, '')) LIKE 'KXMULTI%' "
            "   OR UPPER(COALESCE(event_id, '')) LIKE 'KXMULTI%'"
        ).fetchone()
        combo_count = int(combo_row[0]) if combo_row is not None else 0

        distinct_markets = con.execute(
            "SELECT DISTINCT venue, market_id, event_id, title, category FROM historical"
        ).fetchall()
        crypto_short_term_ids = sorted(
            str(market_id)
            for venue, market_id, event_id, title, category in distinct_markets
            if _is_crypto_short_term_row(
                venue=venue,
                market_id=market_id,
                event_id=event_id,
                title=title,
                category=category,
            )
        )
        unexpected_venues = sorted(
            {str(venue) for venue, *_ in distinct_markets if venue not in _VALID_VENUES}
        )

        exclusions_ok = True
        if combo_count > 0:
            failures.append(
                f"(h) Found {combo_count} row(s) matching excluded KXMVE*/KXMULTI* prefix."
            )
            exclusions_ok = False
        if crypto_short_term_ids:
            sample = ", ".join(crypto_short_term_ids[:5])
            failures.append(
                f"(h) Found {len(crypto_short_term_ids)} excluded 5m/15m crypto market(s) "
                f"(sample: {sample})."
            )
            exclusions_ok = False
        if unexpected_venues:
            failures.append(f"(h) Found unexpected venue value(s): {unexpected_venues}.")
            exclusions_ok = False
        if total_rows == 0:
            exclusions_ok = False
        checks["no_excluded_markets"] = exclusions_ok

        # Breakdowns by venue, category, tau bucket, and truncated trades.
        venue_rows = con.execute(
            "SELECT COALESCE(venue, '<NULL>'), COUNT(*) FROM historical GROUP BY 1 ORDER BY 1"
        ).fetchall()
        rows_by_venue = {str(venue): int(count) for venue, count in venue_rows}

        cat_rows = con.execute(
            "SELECT COALESCE(NULLIF(TRIM(category), ''), 'uncategorized'), COUNT(*) "
            "FROM historical GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
        ).fetchall()
        rows_by_category = {str(cat): int(count) for cat, count in cat_rows}

        tau_rows = con.execute(
            "SELECT CASE "
            "  WHEN tau_days < 1 THEN '<1d' "
            "  WHEN tau_days < 3 THEN '1-3d' "
            "  WHEN tau_days < 7 THEN '3-7d' "
            "  WHEN tau_days <= 30 THEN '7-30d' "
            "  ELSE '>30d' END AS bucket, COUNT(*) "
            "FROM historical WHERE tau_days IS NOT NULL AND tau_days > 0 "
            "GROUP BY 1"
        ).fetchall()
        raw_tau_map = {str(bucket): int(count) for bucket, count in tau_rows}
        rows_by_tau_bucket = {bucket: raw_tau_map.get(bucket, 0) for bucket in TAU_BUCKET_ORDER}

        trunc_row = con.execute(
            "SELECT COUNT(*) FROM historical WHERE COALESCE(trades_truncated, FALSE)"
        ).fetchone()
        truncated_volume_count = int(trunc_row[0]) if trunc_row is not None else 0

    return HistoricalVerificationReport(
        matched_files=matched_files,
        total_size_bytes=total_size_bytes,
        total_rows=total_rows,
        rows_by_venue=rows_by_venue,
        rows_by_category=rows_by_category,
        rows_by_tau_bucket=rows_by_tau_bucket,
        short_tau_lt_1d_count=short_tau_lt_1d_count,
        truncated_volume_count=truncated_volume_count,
        checks=checks,
        failures=tuple(failures),
        allow_no_short_tau=allow_no_short_tau,
    )


def format_markdown_summary(report: HistoricalVerificationReport) -> str:
    """Render a compact Markdown verification report across all 8 invariants and breakdowns."""
    size_kb = report.total_size_bytes / 1024.0
    status = "PASS" if report.ok else "FAIL"
    short_pct = (
        (100.0 * report.short_tau_lt_1d_count / report.total_rows) if report.total_rows > 0 else 0.0
    )

    short_tau_suffix = " (waived via --allow-no-short-tau)" if report.allow_no_short_tau else ""
    check_labels: tuple[tuple[str, str], ...] = (
        ("schema_version_v1", "(a) `schema_version == 'v1'` on 100% of rows (>= 1 row)"),
        ("no_duplicates", "(b) Zero nulls & zero duplicates on `(venue, market_id)`"),
        ("min_point_in_time_volume", "(c) 100% of rows have `vol_usd_le_t >= min_vol_usd`"),
        ("price_in_bounds", "(d) 100% of rows have `p_mkt` within `[min_price, max_price]`"),
        (
            "positive_tau_and_causal_ts",
            "(e) 100% of rows satisfy `tau_days > 0`, pre-resolution buffer, & `tau` consistency",
        ),
        (
            "short_tau_lt_1d_coverage",
            f"(f) Presence of `0 < tau_days < 1` (`tau < 1d`){short_tau_suffix}",
        ),
        (
            "valid_outcomes_and_no_leakage_columns",
            "(g) 100% `outcome_y IN (0, 1)` & zero forbidden leakage columns",
        ),
        ("no_excluded_markets", "(h) Zero `KXMVE*`/`KXMULTI*` & zero 5m/15m crypto markets"),
    )

    lines: list[str] = [
        f"## Historical Backfill Verification ({status})",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Files verified | {len(report.matched_files)} |",
        f"| Total size | {size_kb:.2f} KB ({report.total_size_bytes} B) |",
        f"| Total rows | {report.total_rows} |",
        f"| Rows (`polymarket`) | {report.rows_by_venue.get('polymarket', 0)} |",
        f"| Rows (`kalshi`) | {report.rows_by_venue.get('kalshi', 0)} |",
        f"| Short tau (`<1d`) | {report.short_tau_lt_1d_count} ({short_pct:.1f}%) |",
        f"| Truncated trade volume | {report.truncated_volume_count} |",
        "",
        "| Invariant | Status |",
        "| --- | --- |",
    ]
    for key, label in check_labels:
        check_status = "PASS" if report.checks.get(key, False) else "FAIL"
        lines.append(f"| {label} | {check_status} |")

    lines.extend(["", "| Tau Bucket | Rows |", "| --- | ---: |"])
    for bucket in TAU_BUCKET_ORDER:
        lines.append(f"| `{bucket}` | {report.rows_by_tau_bucket.get(bucket, 0)} |")

    if report.rows_by_category:
        lines.extend(["", "| Category | Rows |", "| --- | ---: |"])
        for category, count in report.rows_by_category.items():
            lines.append(f"| `{category}` | {count} |")

    if report.failures:
        lines.extend(["", "### Failures"])
        for failure in report.failures:
            lines.append(f"- {failure}")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``verify_historical_backfill.py``."""
    parser = argparse.ArgumentParser(
        prog="verify_historical_backfill.py",
        description=(
            "Verify historical calibration Parquet files against 8 DuckDB invariants "
            "and print breakdowns by venue, category, and tau bucket."
        ),
    )
    parser.add_argument(
        "parquet_inputs",
        nargs="*",
        default=[DEFAULT_HISTORICAL_GLOB],
        help=f"Parquet file path(s) or glob pattern(s) (default: {DEFAULT_HISTORICAL_GLOB}).",
    )
    parser.add_argument(
        "--schema-version",
        type=str,
        default=SCHEMA_VERSION,
        help=f"Expected schema_version value on 100%% of rows (default: {SCHEMA_VERSION}).",
    )
    parser.add_argument(
        "--min-vol-usd",
        type=_parse_decimal_arg,
        default=DEFAULT_MIN_VOL_USD,
        help=f"Minimum required point-in-time USD volume (default: {DEFAULT_MIN_VOL_USD}).",
    )
    parser.add_argument(
        "--min-price",
        type=_parse_decimal_arg,
        default=DEFAULT_MIN_PRICE,
        help=f"Minimum allowed p_mkt bound (default: {DEFAULT_MIN_PRICE}).",
    )
    parser.add_argument(
        "--max-price",
        type=_parse_decimal_arg,
        default=DEFAULT_MAX_PRICE,
        help=f"Maximum allowed p_mkt bound (default: {DEFAULT_MAX_PRICE}).",
    )
    parser.add_argument(
        "--pre-resolution-buffer-hours",
        type=_parse_positive_int_arg,
        default=DEFAULT_PRE_RESOLUTION_BUFFER_HOURS,
        help=(
            "Minimum pre-resolution anti-oracle buffer in hours "
            f"(default: {DEFAULT_PRE_RESOLUTION_BUFFER_HOURS})."
        ),
    )
    parser.add_argument(
        "--allow-no-short-tau",
        action="store_true",
        default=False,
        help="Allow 0 rows in the tau < 1d bucket (intended only for minimal fixtures).",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional file path where the Markdown verification summary is written.",
    )
    parser.add_argument(
        "--write-step-summary",
        action="store_true",
        default=False,
        help="Append the Markdown summary to $GITHUB_STEP_SUMMARY when the env var is set.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run historical backfill verification CLI and return 0 on pass or 1 on failure."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        report = verify_historical_backfill(
            args.parquet_inputs,
            expected_schema_version=args.schema_version,
            min_vol_usd=args.min_vol_usd,
            min_price=args.min_price,
            max_price=args.max_price,
            pre_resolution_buffer_hours=args.pre_resolution_buffer_hours,
            allow_no_short_tau=args.allow_no_short_tau,
        )
    except Exception as exc:
        print(f"ERROR: Historical backfill verification failed: {exc}", file=sys.stderr)
        return 1

    summary_md = format_markdown_summary(report)
    print(summary_md, end="")

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(summary_md, encoding="utf-8")

    if args.write_step_summary:
        step_summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if step_summary_path:
            with Path(step_summary_path).open("a", encoding="utf-8") as handle:
                handle.write(summary_md)

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
