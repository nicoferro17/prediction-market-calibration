"""Shared, pure, deterministic EDA utilities for Week 5 calibration analysis.

Provides single-venue Parquet loading with Pillar 1 anti-leakage guards
(explicitly dropping ``hist_yes_bid`` and ``hist_yes_ask``), canonical category
mapping across Kalshi series tickers and Polymarket categories/fee types,
contract-structure classification, within-venue volume tertiles, tau bucketing,
and cluster-aware statistical power assessment.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, cast

import polars as pl

from pm_quant.evaluation import resolve_cluster_ids
from pm_quant.ingest.backfill_guards import (
    TAU_BUCKET_ORDER,
    TAU_CONSISTENCY_TOLERANCE,
    assert_no_leakage_columns,
    classify_tau_bucket,
)
from pm_quant.ingest.historical_schema import (
    DEFAULT_MAX_PRICE,
    DEFAULT_MIN_PRICE,
    DEFAULT_MIN_VOL_USD,
    DEFAULT_PRE_RESOLUTION_BUFFER_HOURS,
    read_historical_duckdb,
)
from pm_quant.ingest.schemas import Venue

PowerStatus = Literal["ok", "low_power", "insufficient"]
YesNoFlag = Literal["yes_no", "symmetric_non_yes_no"]
ContractSubclass = Literal[
    "neg_risk_bracket",
    "standalone_binary",
    "sports_head_to_head",
    "threshold_or_bracket",
]
VolumeTier = Literal["low_vol", "mid_vol", "high_vol"]

VENUES: Final[tuple[Venue, ...]] = ("polymarket", "kalshi")
DEFAULT_DATA_DIR: Final[Path] = Path("data/historical")
PILLAR1_EXCLUDED_COLUMNS: Final[tuple[str, ...]] = ("hist_yes_bid", "hist_yes_ask")
VOLUME_TIER_ORDER: Final[tuple[VolumeTier, ...]] = ("low_vol", "mid_vol", "high_vol")
TAU_BUCKET_COLLAPSED_ORDER: Final[tuple[str, ...]] = ("<1d", "1-3d", "3-7d", ">=7d")
SMALL_CATEGORY_LABEL: Final[str] = "other_categories"
SMALL_CATEGORY_MIN_N: Final[int] = 15

_MIN_BUFFER_SECONDS: Final[int] = DEFAULT_PRE_RESOLUTION_BUFFER_HOURS * 3600
_MIN_VOL_FLOAT: Final[float] = float(DEFAULT_MIN_VOL_USD)
_MIN_PRICE_FLOAT: Final[float] = float(DEFAULT_MIN_PRICE)
_MAX_PRICE_FLOAT: Final[float] = float(DEFAULT_MAX_PRICE)
_TAU_TOLERANCE_FLOAT: Final[float] = float(TAU_CONSISTENCY_TOLERANCE)
_MICROSECONDS_PER_DAY_FLOAT: Final[float] = 86_400_000_000.0

_KALSHI_SPORTS_TICKERS: Final[frozenset[str]] = frozenset(
    {
        "KXNFLGAME",
        "KXNBAGAME",
        "KXMLBGAME",
        "KXNHLGAME",
        "KXDOTA2GAME",
        "KXEUROLEAGUESPREAD",
        "KXITFWMATCH",
    }
)
_KALSHI_ECONOMICS_TICKERS: Final[frozenset[str]] = frozenset(
    {
        "KXPAYROLLS",
        "KXCPI",
        "KXGDP",
        "KXFED",
    }
)
_KALSHI_FINANCE_TICKERS: Final[frozenset[str]] = frozenset(
    {
        "KXWTI",
        "KXINX",
        "KXNASDAQ100",
    }
)
_KALSHI_WEATHER_PREFIXES: Final[tuple[str, ...]] = ("KXHIGH", "KXLOWT")

_POLYMARKET_EXACT_FEE_MAP: Final[dict[str, str]] = {
    "politics_fees": "politics",
    "economics_fees": "economics",
    "culture_fees": "culture",
    "tech_fees": "tech",
}
_POLYMARKET_PREFIX_FEE_MAP: Final[tuple[tuple[str, str], ...]] = (
    ("sports_fees", "sports"),
    ("crypto_fees", "crypto"),
    ("finance", "finance"),
    ("weather", "weather"),
)


@dataclass(frozen=True, slots=True)
class ContractStructure:
    """Strict YES/NO flag paired with venue-specific structural contract subclass."""

    yes_no_flag: YesNoFlag
    structural_subclass: ContractSubclass


@dataclass(frozen=True, slots=True)
class PowerAssessment:
    """Cluster-aware sample-size power classification for an EDA stratum."""

    n_obs: int
    n_clusters: int
    cluster_ratio: float
    status: PowerStatus

    def __post_init__(self) -> None:
        if self.n_obs < 0 or self.n_clusters < 0:
            raise ValueError(
                f"n_obs ({self.n_obs}) and n_clusters ({self.n_clusters}) must be non-negative"
            )
        if self.n_obs > 0 and self.n_clusters == 0:
            raise ValueError("n_clusters must be > 0 whenever n_obs > 0")

    def to_dict(self) -> dict[str, int | float | str]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "n_obs": self.n_obs,
            "n_clusters": self.n_clusters,
            "cluster_ratio": round(self.cluster_ratio, 6),
            "status": self.status,
        }


def assess_power(n_obs: int, n_clusters: int) -> PowerAssessment:
    """Classify stratum power from observation count ``N`` and cluster count ``G``.

    Thresholds:
    - ``'insufficient'`` if ``n_obs < 15`` or ``n_clusters < 10``
    - ``'low_power'`` if ``n_obs < 30`` or ``n_clusters < 20``
    - ``'ok'`` otherwise
    """
    if isinstance(n_obs, bool) or isinstance(n_clusters, bool) or n_obs < 0 or n_clusters < 0:
        raise ValueError(
            f"n_obs ({n_obs!r}) and n_clusters ({n_clusters!r}) must be non-negative integers"
        )
    if n_obs > 0 and n_clusters == 0:
        raise ValueError("n_clusters must be >= 1 when n_obs > 0")

    ratio = float(n_obs) / float(n_clusters) if n_clusters > 0 else 0.0
    status: PowerStatus
    if n_obs < 15 or n_clusters < 10:
        status = "insufficient"
    elif n_obs < 30 or n_clusters < 20:
        status = "low_power"
    else:
        status = "ok"

    return PowerAssessment(
        n_obs=n_obs,
        n_clusters=n_clusters,
        cluster_ratio=ratio,
        status=status,
    )


def _load_ensure_historical_parquet() -> Callable[..., Path]:
    """Load ``ensure_historical_parquet`` from ``scripts/evaluate_baseline.py``."""
    module_name = "pm_quant_scripts_evaluate_baseline"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return cast(Callable[..., Path], existing.ensure_historical_parquet)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_baseline.py"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load scripts/evaluate_baseline.py from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return cast(Callable[..., Path], module.ensure_historical_parquet)


def validate_venue_eda_frame(frame: pl.DataFrame, venue: Venue) -> pl.DataFrame:
    """Validate all Pillar 1 hard invariants on a single-venue frame and drop bid/ask columns."""
    if venue not in VENUES:
        raise ValueError(f"Unsupported venue {venue!r}; expected one of {VENUES}")

    assert_no_leakage_columns(frame)

    if frame.height == 0:
        raise ValueError(f"Historical EDA frame for venue {venue!r} contains 0 rows")

    required_cols = (
        "venue",
        "market_id",
        "event_id",
        "category",
        "is_yes_no",
        "snapshot_ts_utc",
        "end_time_utc",
        "tau_days",
        "p_mkt",
        "vol_usd_le_t",
        "trades_truncated",
        "outcome_y",
    )
    missing_cols = [col for col in required_cols if col not in frame.columns]
    if missing_cols:
        raise ValueError(f"Historical EDA frame missing required column(s): {missing_cols}")

    observed_venues = sorted(str(v) for v in frame["venue"].unique().to_list())
    if observed_venues != [venue]:
        raise ValueError(f"Expected strictly single venue {venue!r}, found {observed_venues!r}")

    unique_keys = frame.select(["venue", "market_id"]).n_unique()
    if unique_keys != frame.height:
        raise ValueError(
            f"Found {frame.height - unique_keys} duplicate (venue, market_id) row(s) in {venue!r}"
        )

    for col in (
        "is_yes_no",
        "snapshot_ts_utc",
        "end_time_utc",
        "tau_days",
        "p_mkt",
        "vol_usd_le_t",
        "outcome_y",
    ):
        null_count = frame[col].null_count()
        if null_count > 0:
            raise ValueError(f"Column {col!r} contains {null_count} null value(s) in {venue!r}")

    for ts_col in ("snapshot_ts_utc", "end_time_utc"):
        dtype = frame.schema[ts_col]
        if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
            raise ValueError(
                f"Column {ts_col!r} must be timezone-aware UTC Datetime, got {dtype!r} in {venue!r}"
            )

    tau_f = frame["tau_days"].cast(pl.Float64)
    if bool((~tau_f.is_finite()).any()):
        raise ValueError(f"Found non-finite tau_days (NaN/Inf) in {venue!r}")
    if bool((tau_f <= 0.0).any()):
        raise ValueError(f"Found non-positive tau_days in {venue!r}")

    delta_dur = frame["end_time_utc"] - frame["snapshot_ts_utc"]
    buffer_seconds = delta_dur.dt.total_seconds()
    if bool((buffer_seconds < _MIN_BUFFER_SECONDS).any()):
        raise ValueError(
            f"Found snapshot_ts_utc violating >= {DEFAULT_PRE_RESOLUTION_BUFFER_HOURS}h "
            f"pre-resolution buffer in {venue!r}"
        )

    expected_tau = delta_dur.dt.total_microseconds().cast(pl.Float64) / _MICROSECONDS_PER_DAY_FLOAT
    if bool(((tau_f - expected_tau).abs() > _TAU_TOLERANCE_FLOAT).any()):
        raise ValueError(
            f"Found tau_days inconsistent with (end_time_utc - snapshot_ts_utc) "
            f"(tolerance {TAU_CONSISTENCY_TOLERANCE}d) in {venue!r}"
        )

    vol_f = frame["vol_usd_le_t"].cast(pl.Float64)
    if bool((~vol_f.is_finite()).any()):
        raise ValueError(f"Found non-finite vol_usd_le_t (NaN/Inf) in {venue!r}")
    if bool((vol_f < _MIN_VOL_FLOAT).any()):
        raise ValueError(f"Found vol_usd_le_t < {DEFAULT_MIN_VOL_USD} USD in {venue!r}")

    p_f = frame["p_mkt"].cast(pl.Float64)
    if bool((~p_f.is_finite()).any()):
        raise ValueError(f"Found non-finite p_mkt (NaN/Inf) in {venue!r}")
    if bool(((p_f < _MIN_PRICE_FLOAT) | (p_f > _MAX_PRICE_FLOAT)).any()):
        raise ValueError(
            f"Found p_mkt outside [{DEFAULT_MIN_PRICE}, {DEFAULT_MAX_PRICE}] in {venue!r}"
        )

    y_i = frame["outcome_y"].cast(pl.Int64)
    if bool((~y_i.is_in([0, 1])).any()):
        raise ValueError(f"Found non-binary outcome_y outside {{0, 1}} in {venue!r}")

    cols_to_drop = [col for col in PILLAR1_EXCLUDED_COLUMNS if col in frame.columns]
    if cols_to_drop:
        frame = frame.drop(cols_to_drop)

    return frame


def load_venue_eda_frame(
    venue: Venue,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    download_hf: bool = False,
    repo_id: str | None = None,
    downloader: Callable[..., str] | None = None,
) -> pl.DataFrame:
    """Load, validate, and sanitize a single-venue historical Parquet for Pillar 1 EDA.

    Reuses ``ensure_historical_parquet()`` and ``read_historical_duckdb()``,
    enforces ``assert_no_leakage_columns()`` and all hard dataset invariants,
    and explicitly drops ``hist_yes_bid`` and ``hist_yes_ask`` before returning.
    """
    ensure_parquet = _load_ensure_historical_parquet()
    parquet_path = ensure_parquet(
        venue,
        Path(data_dir),
        download_hf=download_hf,
        repo_id=repo_id,
        downloader=downloader,
    )
    frame = read_historical_duckdb(parquet_path)
    return validate_venue_eda_frame(frame, venue)


def map_canonical_category(
    venue: Venue,
    category: str | None,
    fee_type: str | None,
) -> str:
    """Deterministically map venue-specific raw category / fee_type into canonical taxonomy."""
    if venue == "kalshi":
        ticker = (category or "").strip().upper()
        if not ticker:
            return "other"
        if ticker in _KALSHI_SPORTS_TICKERS:
            return "sports"
        if ticker in _KALSHI_ECONOMICS_TICKERS:
            return "economics"
        if ticker.startswith(_KALSHI_WEATHER_PREFIXES):
            return "weather"
        if ticker in _KALSHI_FINANCE_TICKERS:
            return "finance"
        return "other"

    if venue == "polymarket":
        raw_cat = (category or "").strip().lower()
        if raw_cat:
            return raw_cat
        raw_fee = (fee_type or "").strip().lower()
        if not raw_fee:
            return "other"
        if raw_fee in _POLYMARKET_EXACT_FEE_MAP:
            return _POLYMARKET_EXACT_FEE_MAP[raw_fee]
        for prefix, canonical in _POLYMARKET_PREFIX_FEE_MAP:
            if raw_fee.startswith(prefix):
                return canonical
        return "other"

    raise ValueError(f"Unsupported venue {venue!r}; expected one of {VENUES}")


def collapse_small_categories(
    series: pl.Series,
    min_n: int = SMALL_CATEGORY_MIN_N,
) -> pl.Series:
    """Collapse categories with fewer than ``min_n`` rows into ``'other_categories'``."""
    if isinstance(min_n, bool) or min_n < 1:
        raise ValueError(f"min_n must be an integer >= 1, got {min_n!r}")

    values = [str(v) if v is not None else "other" for v in series.to_list()]
    counts: dict[str, int] = {}
    for val in values:
        counts[val] = counts.get(val, 0) + 1

    collapsed = [val if counts[val] >= min_n else SMALL_CATEGORY_LABEL for val in values]
    return pl.Series(
        name=series.name or "canonical_category_collapsed", values=collapsed, dtype=pl.String
    )


def classify_contract_structure(
    venue: Venue,
    is_yes_no: bool,
    raw_category: str | None,
    neg_risk: bool | None,
) -> ContractStructure:
    """Preserve strict ``is_yes_no`` flag and derive venue-specific structural subclass."""
    if venue not in VENUES:
        raise ValueError(f"Unsupported venue {venue!r}; expected one of {VENUES}")

    yes_no_flag: YesNoFlag = "yes_no" if bool(is_yes_no) else "symmetric_non_yes_no"

    subclass: ContractSubclass
    if venue == "polymarket":
        subclass = "neg_risk_bracket" if neg_risk is True else "standalone_binary"
    else:
        ticker = (raw_category or "").strip().upper()
        if (ticker.startswith("KX") and ticker.endswith("GAME")) or "MATCH" in ticker:
            subclass = "sports_head_to_head"
        else:
            subclass = "threshold_or_bracket"

    return ContractStructure(yes_no_flag=yes_no_flag, structural_subclass=subclass)


def assign_venue_volume_tertiles(df: pl.DataFrame) -> pl.DataFrame:
    """Assign within-venue volume tertiles (``low_vol``, ``mid_vol``, ``high_vol``).

    Raises ``ValueError`` if ``df`` is empty, missing required columns, or
    contains more than one venue (cross-venue volume pooling is forbidden).
    """
    if "venue" not in df.columns or "vol_usd_le_t" not in df.columns:
        raise ValueError("DataFrame must contain 'venue' and 'vol_usd_le_t' columns")
    if df.height == 0:
        raise ValueError("Cannot compute volume tertiles on an empty DataFrame")

    unique_venues = df["venue"].drop_nulls().unique().to_list()
    if len(unique_venues) != 1:
        raise ValueError(
            "assign_venue_volume_tertiles requires strictly 1 venue; "
            f"found {sorted(str(v) for v in unique_venues)!r}"
        )

    vol = df["vol_usd_le_t"].cast(pl.Float64)
    if vol.null_count() > 0 or bool((~vol.is_finite()).any()):
        raise ValueError("vol_usd_le_t must not contain null or non-finite values")

    q1_raw = vol.quantile(1.0 / 3.0, interpolation="linear")
    q2_raw = vol.quantile(2.0 / 3.0, interpolation="linear")
    assert q1_raw is not None and q2_raw is not None
    q1 = float(q1_raw)
    q2 = float(q2_raw)

    tier_expr = (
        pl.when(pl.col("vol_usd_le_t").cast(pl.Float64) <= q1)
        .then(pl.lit("low_vol"))
        .when(pl.col("vol_usd_le_t").cast(pl.Float64) <= q2)
        .then(pl.lit("mid_vol"))
        .otherwise(pl.lit("high_vol"))
        .alias("vol_tier")
    )
    return df.with_columns(tier_expr)


def collapse_tau_bucket(tau_bucket: str) -> str:
    """Collapse the 5 standard tau buckets into 4 buckets (merging ``7-30d`` and ``>30d``)."""
    if tau_bucket in ("<1d", "1-3d", "3-7d"):
        return tau_bucket
    if tau_bucket in ("7-30d", ">30d"):
        return ">=7d"
    raise ValueError(f"Unexpected tau_bucket {tau_bucket!r}; expected one of {TAU_BUCKET_ORDER}")


def _to_decimal_tau(value: Decimal | float | int) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def enrich_venue_eda_frame(
    df: pl.DataFrame,
    *,
    min_category_n: int = SMALL_CATEGORY_MIN_N,
) -> pl.DataFrame:
    """Attach categories, contract structure, volume tertiles, tau buckets, and clusters."""
    if df.height == 0:
        raise ValueError("Cannot enrich an empty DataFrame")

    unique_venues = df["venue"].drop_nulls().unique().to_list()
    if len(unique_venues) != 1:
        raise ValueError(
            "enrich_venue_eda_frame requires strictly 1 venue; "
            f"found {sorted(str(v) for v in unique_venues)!r}"
        )
    venue = cast(Venue, str(unique_venues[0]))

    categories = df["category"].to_list()
    fee_types = df["fee_type"].to_list() if "fee_type" in df.columns else [None] * df.height
    is_yes_nos = df["is_yes_no"].to_list()
    if any(yn is None for yn in is_yes_nos):
        raise ValueError("Column 'is_yes_no' must not contain null values")
    neg_risks = df["neg_risk"].to_list() if "neg_risk" in df.columns else [None] * df.height
    tau_values = df["tau_days"].to_list()

    canonical_cats = [
        map_canonical_category(venue, raw_cat, raw_fee)
        for raw_cat, raw_fee in zip(categories, fee_types, strict=True)
    ]
    structures = [
        classify_contract_structure(venue, bool(yn), raw_cat, nr)
        for yn, raw_cat, nr in zip(is_yes_nos, categories, neg_risks, strict=True)
    ]
    tau_buckets = [classify_tau_bucket(_to_decimal_tau(tau)) for tau in tau_values]
    tau_buckets_collapsed = [collapse_tau_bucket(bucket) for bucket in tau_buckets]

    canonical_series = pl.Series("canonical_category", canonical_cats, dtype=pl.String)
    collapsed_series = collapse_small_categories(canonical_series, min_n=min_category_n).alias(
        "canonical_category_collapsed"
    )
    cluster_ids = resolve_cluster_ids(
        df["event_id"],
        market_ids=df["market_id"],
        venues=df["venue"],
    )

    enriched = df.with_columns(
        canonical_series,
        collapsed_series,
        pl.Series("yes_no_flag", [s.yes_no_flag for s in structures], dtype=pl.String),
        pl.Series(
            "contract_subclass", [s.structural_subclass for s in structures], dtype=pl.String
        ),
        pl.Series("tau_bucket", tau_buckets, dtype=pl.String),
        pl.Series("tau_bucket_collapsed", tau_buckets_collapsed, dtype=pl.String),
        pl.Series("cluster_id", [str(c) for c in cluster_ids], dtype=pl.String),
    )
    return assign_venue_volume_tertiles(enriched)
