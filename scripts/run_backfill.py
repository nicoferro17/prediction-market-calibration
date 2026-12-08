"""Resumable CLI runner for historical point-in-time backfill (Polymarket & Kalshi).

Orchestrates finite-perimeter backfill discovery, strict pure anti-leakage
guards, atomic Zstandard Parquet output (``<output_dir>/<venue>_v1.parquet``),
DuckDB 8-invariant verification, and optional idempotent upload to Hugging Face
Datasets (``historical/<venue>_v1.parquet``).

Run with:
    uv run python scripts/run_backfill.py --venue all --months 6 \\
        --max-markets-per-venue 20 --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Final, cast

from pm_quant.ingest import (
    DEFAULT_BACKFILL_CACHE_DIR,
    DEFAULT_BACKFILL_MAX_CONCURRENCY,
    DEFAULT_BACKFILL_SEED,
    DEFAULT_KALSHI_MAX_ARCHIVED_PAGES,
    DEFAULT_KALSHI_MAX_LIVE_PAGES,
    DEFAULT_MAX_GAMMA_PAGES,
    DEFAULT_MAX_TRADE_PAGES_PER_BATCH,
    DEFAULT_OVERSAMPLE_FACTOR,
    TAU_BUCKET_ORDER,
    BackfillAuditReport,
    BackfillPerimeter,
    HistoricalSnapshotRecord,
    Venue,
    apply_backfill_guards,
    backfill_kalshi,
    backfill_polymarket,
    default_checkpoint_path,
    upload_historical_parquet,
    write_historical_parquet,
)

DEFAULT_HISTORICAL_OUTPUT_DIR: Final[Path] = Path("data/historical")
DEFAULT_CLI_MAX_MARKETS_PER_VENUE: Final[int] = 400
DEFAULT_MONTHS: Final[int] = 6

logger = logging.getLogger(__name__)


def _load_verifier_module() -> ModuleType:
    """Dynamically load sibling ``scripts/verify_historical_backfill.py``."""
    script_path = Path(__file__).resolve().parent / "verify_historical_backfill.py"
    module_name = "verify_historical_backfill"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load verifier script at {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _parse_utc_datetime(raw: str) -> datetime:
    """Parse ``YYYY-MM-DD`` or timezone-aware ISO-8601 timestamp into UTC."""
    text = raw.strip()
    if not text:
        raise argparse.ArgumentTypeError("date/timestamp argument cannot be empty")
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            parsed_date = datetime.fromisoformat(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid date {raw!r}: expected YYYY-MM-DD or ISO-8601 UTC"
            ) from exc
        return parsed_date.replace(tzinfo=UTC)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid ISO-8601 timestamp {raw!r}: expected YYYY-MM-DD or aware ISO-8601"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            f"timestamp {raw!r} must include a timezone offset (e.g. 'Z' or '+00:00')"
        )
    return parsed.astimezone(UTC)


def _parse_positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"value must be >= 1, got {value}")
    return value


def _parse_non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"value must be >= 0, got {value}")
    return value


def _parse_oversample_factor(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value {raw!r}") from exc
    if value < 1.0:
        raise argparse.ArgumentTypeError(f"--oversample-factor must be >= 1.0, got {value}")
    return value


def _parse_csv_tokens(raw: str) -> tuple[str, ...]:
    seen: set[str] = set()
    tokens: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            tokens.append(cleaned)
    return tuple(tokens)


def build_perimeter(
    *,
    months: int = DEFAULT_MONTHS,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    max_markets_per_venue: int = DEFAULT_CLI_MAX_MARKETS_PER_VENUE,
    seed: int = DEFAULT_BACKFILL_SEED,
) -> BackfillPerimeter:
    """Resolve deterministic UTC perimeter bounds for backfill and checkpoint hashing."""
    resolved_end = (
        end_date
        if end_date is not None
        else datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    )
    resolved_start = (
        start_date if start_date is not None else resolved_end - timedelta(days=30 * months)
    )
    return BackfillPerimeter(
        start_date_utc=resolved_start,
        end_date_utc=resolved_end,
        max_markets_per_venue=max_markets_per_venue,
        seed=seed,
    )


def format_audit_report(venue: str, report: BackfillAuditReport, output_path: Path) -> str:
    """Format ``BackfillAuditReport`` as a concise aligned ASCII summary."""
    dropped_total = sum(report.dropped_by_reason.values())
    dropped_detail = (
        ", ".join(f"{k}={v}" for k, v in sorted(report.dropped_by_reason.items()))
        if report.dropped_by_reason
        else "none"
    )
    tau_detail = ", ".join(
        f"{bucket}={report.tau_bucket_counts.get(bucket, 0)}" for bucket in TAU_BUCKET_ORDER
    )
    rows: list[tuple[str, str]] = [
        ("Venue", venue),
        ("Input records", str(report.input_count)),
        ("Kept records", str(report.kept_count)),
        ("Dropped total", f"{dropped_total} ({dropped_detail})"),
        ("Short tau (<1d)", str(report.short_tau_lt_1d_count)),
        ("Tau buckets", tau_detail),
        ("Truncated trade vol", str(report.truncated_volume_count)),
        ("Parquet path", str(output_path)),
    ]
    label_w = max(len(k) for k, _ in rows)
    val_w = max(len(v) for _, v in rows)
    sep = f"{'-' * label_w}-+-{'-' * val_w}"
    lines = [f"=== Backfill Audit ({venue}) ===", sep]
    for label, val in rows:
        lines.append(f"{label.ljust(label_w)} | {val}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``run_backfill.py``."""
    parser = argparse.ArgumentParser(
        prog="run_backfill.py",
        description=(
            "Run resumable point-in-time historical backfill for Polymarket and Kalshi, "
            "apply anti-leakage guards, verify 8 DuckDB invariants, and optionally upload to HF."
        ),
    )
    parser.add_argument(
        "--venue",
        choices=("polymarket", "kalshi", "all"),
        default="all",
        help="Target venue(s) to backfill (default: all).",
    )
    parser.add_argument(
        "--months",
        type=_parse_positive_int,
        default=DEFAULT_MONTHS,
        help=(
            "Lookback window in 30-day months when --start-date is omitted "
            f"(default: {DEFAULT_MONTHS})."
        ),
    )
    parser.add_argument(
        "--start-date",
        type=_parse_utc_datetime,
        default=None,
        help="Explicit UTC start date (YYYY-MM-DD or aware ISO-8601).",
    )
    parser.add_argument(
        "--end-date",
        type=_parse_utc_datetime,
        default=None,
        help="Explicit UTC end date (default: today 00:00:00Z for stable resume hashes).",
    )
    parser.add_argument(
        "--max-markets-per-venue",
        type=_parse_positive_int,
        default=DEFAULT_CLI_MAX_MARKETS_PER_VENUE,
        help=(f"Target clean market cap per venue (default: {DEFAULT_CLI_MAX_MARKETS_PER_VENUE})."),
    )
    parser.add_argument(
        "--concurrency",
        type=_parse_positive_int,
        default=DEFAULT_BACKFILL_MAX_CONCURRENCY,
        help=(
            f"Max concurrent HTTP requests per venue (default: {DEFAULT_BACKFILL_MAX_CONCURRENCY})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BACKFILL_SEED,
        help=f"Deterministic SHA-256 seed (default: {DEFAULT_BACKFILL_SEED}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_HISTORICAL_OUTPUT_DIR,
        help=(
            f"Directory for <venue>_v1.parquet outputs (default: {DEFAULT_HISTORICAL_OUTPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_BACKFILL_CACHE_DIR,
        help=f"Directory for resumable JSONL checkpoints (default: {DEFAULT_BACKFILL_CACHE_DIR}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run backfill and DuckDB verification locally, skipping any Hugging Face upload.",
    )
    parser.add_argument(
        "--upload-hf",
        action="store_true",
        default=False,
        help=(
            "Upload verified <venue>_v1.parquet files to Hugging Face Datasets "
            "(ignored when --dry-run is active)."
        ),
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Hugging Face dataset repository ID (overrides HF_DATASET_REPO env var).",
    )
    parser.add_argument(
        "--upload-only",
        type=Path,
        default=None,
        help="Skip API backfill and upload an already-verified <venue>_v1.parquet file.",
    )
    parser.add_argument(
        "--allow-no-short-tau",
        action="store_true",
        default=False,
        help="Allow 0 rows in the tau < 1d bucket during DuckDB verification.",
    )
    parser.add_argument(
        "--oversample-factor",
        type=_parse_oversample_factor,
        default=DEFAULT_OVERSAMPLE_FACTOR,
        help=(
            f"Stratified pre-guard oversampling multiplier (default: {DEFAULT_OVERSAMPLE_FACTOR})."
        ),
    )
    parser.add_argument(
        "--max-gamma-pages",
        type=_parse_non_negative_int,
        default=DEFAULT_MAX_GAMMA_PAGES,
        help=f"Polymarket Gamma discovery page budget (default: {DEFAULT_MAX_GAMMA_PAGES}).",
    )
    parser.add_argument(
        "--max-trade-pages-per-batch",
        type=_parse_positive_int,
        default=DEFAULT_MAX_TRADE_PAGES_PER_BATCH,
        help=(
            "Polymarket /v2/trades pagination cap per mini-batch "
            f"(default: {DEFAULT_MAX_TRADE_PAGES_PER_BATCH})."
        ),
    )
    parser.add_argument(
        "--max-kalshi-live-pages",
        type=_parse_non_negative_int,
        default=DEFAULT_KALSHI_MAX_LIVE_PAGES,
        help=f"Kalshi /markets discovery page budget (default: {DEFAULT_KALSHI_MAX_LIVE_PAGES}).",
    )
    parser.add_argument(
        "--max-kalshi-archived-pages",
        type=_parse_non_negative_int,
        default=DEFAULT_KALSHI_MAX_ARCHIVED_PAGES,
        help=(
            "Kalshi /historical/markets discovery page budget "
            f"(default: {DEFAULT_KALSHI_MAX_ARCHIVED_PAGES})."
        ),
    )
    parser.add_argument(
        "--kalshi-target-series",
        type=_parse_csv_tokens,
        default=None,
        help="Optional comma-separated Kalshi series_ticker values to target.",
    )
    return parser


async def _run_venue_backfill(
    venue: Venue,
    perimeter: BackfillPerimeter,
    args: argparse.Namespace,
) -> list[HistoricalSnapshotRecord]:
    checkpoint_path = default_checkpoint_path(
        venue,
        perimeter,
        base_dir=args.checkpoint_dir,
    )
    if venue == "polymarket":
        return await backfill_polymarket(
            perimeter,
            checkpoint_path=checkpoint_path,
            max_gamma_pages=args.max_gamma_pages,
            max_trade_pages_per_batch=args.max_trade_pages_per_batch,
            max_concurrency=args.concurrency,
            oversample_factor=args.oversample_factor,
        )
    return await backfill_kalshi(
        perimeter,
        checkpoint_path=checkpoint_path,
        max_live_pages=args.max_kalshi_live_pages,
        max_archived_pages=args.max_kalshi_archived_pages,
        max_concurrency=args.concurrency,
        oversample_factor=args.oversample_factor,
        target_series=args.kalshi_target_series,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the historical backfill pipeline CLI and return 0 on success."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    verifier = _load_verifier_module()

    if args.upload_only is not None:
        if args.dry_run:
            msg = "Skipping Hugging Face upload because --dry-run is active."
            logger.info(msg)
            print(f"INFO: {msg}")
            return 0
        try:
            report = verifier.verify_historical_backfill(
                args.upload_only,
                allow_no_short_tau=args.allow_no_short_tau,
            )
            print(verifier.format_markdown_summary(report), end="")
            if not report.ok:
                print(
                    f"ERROR: Verification failed for {args.upload_only}; aborting HF upload.",
                    file=sys.stderr,
                )
                return 1
            upload_ref = upload_historical_parquet(
                args.upload_only,
                repo_id=args.hf_repo,
            )
        except Exception as exc:
            print(f"ERROR: Hugging Face historical upload failed: {exc}", file=sys.stderr)
            return 1
        print(f"HF upload: {upload_ref}")
        return 0

    try:
        perimeter = build_perimeter(
            months=args.months,
            start_date=args.start_date,
            end_date=args.end_date,
            max_markets_per_venue=args.max_markets_per_venue,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"ERROR: Invalid backfill perimeter: {exc}", file=sys.stderr)
        return 2

    target_venues: tuple[Venue, ...] = (
        ("polymarket", "kalshi") if args.venue == "all" else (cast(Venue, args.venue),)
    )

    verified_entries: list[tuple[Venue, Path]] = []
    for venue in target_venues:
        try:
            raw_records = asyncio.run(_run_venue_backfill(venue, perimeter, args))
            guarded_records, audit = apply_backfill_guards(
                raw_records,
                perimeter,
                on_duplicate="raise",
            )
            output_path = Path(args.output_dir) / f"{venue}_v1.parquet"
            write_historical_parquet(guarded_records, output_path)
            print(format_audit_report(venue, audit, output_path))

            report = verifier.verify_historical_backfill(
                output_path,
                min_vol_usd=perimeter.min_vol_usd,
                min_price=perimeter.min_price,
                max_price=perimeter.max_price,
                pre_resolution_buffer_hours=perimeter.pre_resolution_buffer_hours,
                allow_no_short_tau=args.allow_no_short_tau,
            )
            print(verifier.format_markdown_summary(report), end="")
            if not report.ok:
                print(
                    f"ERROR: Verification failed for {output_path}; skipping HF upload.",
                    file=sys.stderr,
                )
                return 1
            verified_entries.append((venue, output_path))
        except Exception as exc:
            print(f"ERROR: Historical backfill failed for {venue}: {exc}", file=sys.stderr)
            return 1

    if args.venue == "all" and len(verified_entries) == 2:
        try:
            combined_report = verifier.verify_historical_backfill(
                [path for _, path in verified_entries],
                min_vol_usd=perimeter.min_vol_usd,
                min_price=perimeter.min_price,
                max_price=perimeter.max_price,
                pre_resolution_buffer_hours=perimeter.pre_resolution_buffer_hours,
                allow_no_short_tau=args.allow_no_short_tau,
            )
            print(verifier.format_markdown_summary(combined_report), end="")
            if not combined_report.ok:
                print(
                    "ERROR: Combined cross-venue DuckDB verification failed; skipping HF upload.",
                    file=sys.stderr,
                )
                return 1
        except Exception as exc:
            print(f"ERROR: Cross-venue verification failed: {exc}", file=sys.stderr)
            return 1

    for venue, output_path in verified_entries:
        if args.upload_hf and args.dry_run:
            msg = (
                f"Skipping Hugging Face upload for {output_path.name} because --dry-run is active."
            )
            logger.info(msg)
            print(f"INFO: {msg}")
        elif args.upload_hf:
            try:
                upload_ref = upload_historical_parquet(
                    output_path,
                    repo_id=args.hf_repo,
                )
            except Exception as exc:
                print(
                    f"ERROR: Hugging Face historical upload failed for {venue}: {exc}",
                    file=sys.stderr,
                )
                return 1
            print(f"HF upload ({venue}): {upload_ref}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
