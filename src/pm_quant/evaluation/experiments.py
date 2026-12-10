"""Cumulative experiment registry (``experiments_log.csv``) and honest DSR trial counting.

Governs the immutable 26-column CSV log stored in the repository root. Every
baseline evaluation, cross-validation run, ablation study, final fit, backtest,
and live evaluation appends one validated record atomically via temporary-file
write + ``os.replace``. Separating ``stage='baseline'`` market benchmarks from
research/model trials enables an unfalsifiable trial count ``N`` for the
Week 13 Deflated Sharpe Ratio (DSR).
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl

from pm_quant.evaluation.types import CalibrationSummary

ExperimentStage = Literal["baseline", "cv", "ablation", "final_fit", "backtest", "live"]
ExperimentVenue = Literal["polymarket", "kalshi", "combined"]

EXPERIMENTS_LOG_COLUMNS: Final[tuple[str, ...]] = (
    "experiment_id",
    "timestamp_utc",
    "git_sha",
    "stage",
    "venue",
    "model_name",
    "model_family",
    "dataset_version",
    "n_obs",
    "n_clusters",
    "brier_score",
    "brier_ci_low",
    "brier_ci_high",
    "murphy_reliability",
    "murphy_resolution",
    "murphy_uncertainty",
    "log_loss",
    "log_loss_ci_low",
    "log_loss_ci_high",
    "ece_uniform",
    "ece_quantile",
    "spiegelhalter_z",
    "spiegelhalter_p",
    "sharpe_oos",
    "params_json",
    "notes",
)

VALID_EXPERIMENT_STAGES: Final[frozenset[str]] = frozenset(
    {"baseline", "cv", "ablation", "final_fit", "backtest", "live"}
)
VALID_EXPERIMENT_VENUES: Final[frozenset[str]] = frozenset({"polymarket", "kalshi", "combined"})

EXPERIMENTS_LOG_POLARS_SCHEMA: Final[dict[str, pl.DataType]] = {
    "experiment_id": pl.String(),
    "timestamp_utc": pl.String(),
    "git_sha": pl.String(),
    "stage": pl.String(),
    "venue": pl.String(),
    "model_name": pl.String(),
    "model_family": pl.String(),
    "dataset_version": pl.String(),
    "n_obs": pl.Int64(),
    "n_clusters": pl.Int64(),
    "brier_score": pl.Float64(),
    "brier_ci_low": pl.Float64(),
    "brier_ci_high": pl.Float64(),
    "murphy_reliability": pl.Float64(),
    "murphy_resolution": pl.Float64(),
    "murphy_uncertainty": pl.Float64(),
    "log_loss": pl.Float64(),
    "log_loss_ci_low": pl.Float64(),
    "log_loss_ci_high": pl.Float64(),
    "ece_uniform": pl.Float64(),
    "ece_quantile": pl.Float64(),
    "spiegelhalter_z": pl.Float64(),
    "spiegelhalter_p": pl.Float64(),
    "sharpe_oos": pl.Float64(),
    "params_json": pl.String(),
    "notes": pl.String(),
}


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1, got {value!r}")
    return value


def _require_finite_float(
    value: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a finite float, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{field_name} must be >= {min_val}, got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{field_name} must be <= {max_val}, got {val!r}")
    return val


def _validate_optional_float(
    value: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, field_name, min_val=min_val, max_val=max_val)


def canonicalize_params_json(params: Mapping[str, Any] | str | None) -> str:
    """Validate and serialize experiment parameters as deterministic sorted JSON.

    Rejects malformed JSON strings and non-standard NaN/Infinity tokens.
    """
    if params is None:
        return "{}"
    if isinstance(params, str):
        if not params.strip():
            raise ValueError("params_json must be valid JSON (non-empty string)")
        try:
            parsed = json.loads(params)
        except json.JSONDecodeError as exc:
            raise ValueError(f"params_json is not valid JSON: {exc}") from exc
        try:
            return json.dumps(parsed, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"params_json contains non-RFC-8259 values: {exc}") from exc
    if isinstance(params, Mapping):
        try:
            return json.dumps(dict(params), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"params cannot be serialized to strict JSON: {exc}") from exc
    raise ValueError(f"params must be a Mapping, JSON string, or None, got {type(params).__name__}")


def resolve_git_sha() -> str:
    """Return the short Git HEAD commit SHA, falling back to ``'unknown'`` if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "unknown"


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """Validated immutable record matching the 26 canonical columns of ``experiments_log.csv``."""

    experiment_id: str
    timestamp_utc: datetime
    git_sha: str
    stage: ExperimentStage
    venue: ExperimentVenue
    model_name: str
    model_family: str
    dataset_version: str
    n_obs: int
    n_clusters: int
    brier_score: float
    brier_ci_low: float
    brier_ci_high: float
    murphy_reliability: float
    murphy_resolution: float
    murphy_uncertainty: float
    log_loss: float
    log_loss_ci_low: float
    log_loss_ci_high: float
    ece_uniform: float
    ece_quantile: float
    spiegelhalter_z: float | None = None
    spiegelhalter_p: float | None = None
    sharpe_oos: float | None = None
    params_json: str = "{}"
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "experiment_id", _require_non_empty_str(self.experiment_id, "experiment_id")
        )
        if not isinstance(self.timestamp_utc, datetime) or (
            self.timestamp_utc.tzinfo is None or self.timestamp_utc.utcoffset() is None
        ):
            raise ValueError(
                f"timestamp_utc must be a timezone-aware UTC datetime, got {self.timestamp_utc!r}"
            )
        object.__setattr__(self, "timestamp_utc", self.timestamp_utc.astimezone(UTC))
        object.__setattr__(self, "git_sha", _require_non_empty_str(self.git_sha, "git_sha"))

        if self.stage not in VALID_EXPERIMENT_STAGES:
            raise ValueError(
                f"stage must be one of {sorted(VALID_EXPERIMENT_STAGES)}, got {self.stage!r}"
            )
        if self.venue not in VALID_EXPERIMENT_VENUES:
            raise ValueError(
                f"venue must be one of {sorted(VALID_EXPERIMENT_VENUES)}, got {self.venue!r}"
            )

        object.__setattr__(
            self, "model_name", _require_non_empty_str(self.model_name, "model_name")
        )
        object.__setattr__(
            self, "model_family", _require_non_empty_str(self.model_family, "model_family")
        )
        object.__setattr__(
            self,
            "dataset_version",
            _require_non_empty_str(self.dataset_version, "dataset_version"),
        )

        n_obs = _require_positive_int(self.n_obs, "n_obs")
        n_clusters = _require_positive_int(self.n_clusters, "n_clusters")
        if n_clusters > n_obs:
            raise ValueError(f"n_clusters ({n_clusters}) cannot exceed n_obs ({n_obs})")

        bs = _require_finite_float(self.brier_score, "brier_score", min_val=0.0, max_val=1.0)
        bs_lo = _require_finite_float(self.brier_ci_low, "brier_ci_low", min_val=0.0, max_val=1.0)
        bs_hi = _require_finite_float(self.brier_ci_high, "brier_ci_high", min_val=0.0, max_val=1.0)
        if bs_lo > bs_hi:
            raise ValueError(f"brier_ci_low ({bs_lo}) must be <= brier_ci_high ({bs_hi})")

        rel = _require_finite_float(self.murphy_reliability, "murphy_reliability", min_val=0.0)
        res = _require_finite_float(self.murphy_resolution, "murphy_resolution", min_val=0.0)
        unc = _require_finite_float(
            self.murphy_uncertainty,
            "murphy_uncertainty",
            min_val=0.0,
            max_val=0.25 + 1e-12,
        )

        ll = _require_finite_float(self.log_loss, "log_loss", min_val=0.0)
        ll_lo = _require_finite_float(self.log_loss_ci_low, "log_loss_ci_low", min_val=0.0)
        ll_hi = _require_finite_float(self.log_loss_ci_high, "log_loss_ci_high", min_val=0.0)
        if ll_lo > ll_hi:
            raise ValueError(f"log_loss_ci_low ({ll_lo}) must be <= log_loss_ci_high ({ll_hi})")

        ece_u = _require_finite_float(self.ece_uniform, "ece_uniform", min_val=0.0, max_val=1.0)
        ece_q = _require_finite_float(self.ece_quantile, "ece_quantile", min_val=0.0, max_val=1.0)

        sp_z = _validate_optional_float(self.spiegelhalter_z, "spiegelhalter_z")
        sp_p = _validate_optional_float(
            self.spiegelhalter_p, "spiegelhalter_p", min_val=0.0, max_val=1.0
        )
        sharpe = _validate_optional_float(self.sharpe_oos, "sharpe_oos")

        normalized_json = canonicalize_params_json(self.params_json)
        if not isinstance(self.notes, str):
            raise ValueError(f"notes must be a string, got {type(self.notes).__name__}")

        object.__setattr__(self, "brier_score", bs)
        object.__setattr__(self, "brier_ci_low", bs_lo)
        object.__setattr__(self, "brier_ci_high", bs_hi)
        object.__setattr__(self, "murphy_reliability", rel)
        object.__setattr__(self, "murphy_resolution", res)
        object.__setattr__(self, "murphy_uncertainty", unc)
        object.__setattr__(self, "log_loss", ll)
        object.__setattr__(self, "log_loss_ci_low", ll_lo)
        object.__setattr__(self, "log_loss_ci_high", ll_hi)
        object.__setattr__(self, "ece_uniform", ece_u)
        object.__setattr__(self, "ece_quantile", ece_q)
        object.__setattr__(self, "spiegelhalter_z", sp_z)
        object.__setattr__(self, "spiegelhalter_p", sp_p)
        object.__setattr__(self, "sharpe_oos", sharpe)
        object.__setattr__(self, "params_json", normalized_json)

    def to_csv_row(self) -> dict[str, str]:
        """Serialize the record into a CSV row mapping matching ``EXPERIMENTS_LOG_COLUMNS``."""

        def _fmt_opt(val: float | None) -> str:
            return "" if val is None else repr(val)

        return {
            "experiment_id": self.experiment_id,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "git_sha": self.git_sha,
            "stage": self.stage,
            "venue": self.venue,
            "model_name": self.model_name,
            "model_family": self.model_family,
            "dataset_version": self.dataset_version,
            "n_obs": str(self.n_obs),
            "n_clusters": str(self.n_clusters),
            "brier_score": repr(self.brier_score),
            "brier_ci_low": repr(self.brier_ci_low),
            "brier_ci_high": repr(self.brier_ci_high),
            "murphy_reliability": repr(self.murphy_reliability),
            "murphy_resolution": repr(self.murphy_resolution),
            "murphy_uncertainty": repr(self.murphy_uncertainty),
            "log_loss": repr(self.log_loss),
            "log_loss_ci_low": repr(self.log_loss_ci_low),
            "log_loss_ci_high": repr(self.log_loss_ci_high),
            "ece_uniform": repr(self.ece_uniform),
            "ece_quantile": repr(self.ece_quantile),
            "spiegelhalter_z": _fmt_opt(self.spiegelhalter_z),
            "spiegelhalter_p": _fmt_opt(self.spiegelhalter_p),
            "sharpe_oos": _fmt_opt(self.sharpe_oos),
            "params_json": self.params_json,
            "notes": self.notes,
        }


def experiment_record_from_summary(
    *,
    experiment_id: str,
    stage: ExperimentStage,
    venue: ExperimentVenue,
    model_name: str,
    model_family: str,
    dataset_version: str,
    summary: CalibrationSummary,
    git_sha: str | None = None,
    params: Mapping[str, Any] | None = None,
    sharpe_oos: float | None = None,
    notes: str = "",
    timestamp_utc: datetime | None = None,
) -> ExperimentRecord:
    """Build a validated :class:`ExperimentRecord` directly from a :class:`CalibrationSummary`."""
    resolved_sha = resolve_git_sha() if git_sha is None else git_sha
    resolved_ts = datetime.now(UTC) if timestamp_utc is None else timestamp_utc

    sp = summary.spiegelhalter
    if sp.is_degenerate or not (math.isfinite(sp.z_stat) and math.isfinite(sp.p_value)):
        sp_z: float | None = None
        sp_p: float | None = None
    else:
        sp_z = sp.z_stat
        sp_p = sp.p_value

    return ExperimentRecord(
        experiment_id=experiment_id,
        timestamp_utc=resolved_ts,
        git_sha=resolved_sha,
        stage=stage,
        venue=venue,
        model_name=model_name,
        model_family=model_family,
        dataset_version=dataset_version,
        n_obs=summary.n_obs,
        n_clusters=summary.n_clusters,
        brier_score=summary.brier.estimate,
        brier_ci_low=summary.brier.ci_low,
        brier_ci_high=summary.brier.ci_high,
        murphy_reliability=summary.murphy_uniform.reliability,
        murphy_resolution=summary.murphy_uniform.resolution,
        murphy_uncertainty=summary.murphy_uniform.uncertainty,
        log_loss=summary.log_loss.estimate,
        log_loss_ci_low=summary.log_loss.ci_low,
        log_loss_ci_high=summary.log_loss.ci_high,
        ece_uniform=summary.ece_uniform.estimate,
        ece_quantile=summary.ece_quantile.estimate,
        spiegelhalter_z=sp_z,
        spiegelhalter_p=sp_p,
        sharpe_oos=sharpe_oos,
        params_json=canonicalize_params_json(params),
        notes=notes,
    )


def _validate_csv_header(fieldnames: list[str] | None, path: Path) -> None:
    expected = list(EXPERIMENTS_LOG_COLUMNS)
    if fieldnames is None:
        raise ValueError(f"Experiments log {path} is empty or missing a CSV header")
    if fieldnames != expected:
        raise ValueError(
            f"Schema drift detected in {path}: expected {len(expected)} canonical columns "
            f"{expected!r}, got {fieldnames!r}"
        )


def append_experiment_records(
    records: Sequence[ExperimentRecord],
    log_path: Path = Path("experiments_log.csv"),
    *,
    allow_duplicate_id: bool = False,
) -> Path:
    """Atomically append one or more ``records`` to ``log_path`` in a single file replacement.

    Creates ``log_path`` with the canonical 26-column header if it does not exist.
    When ``log_path`` already exists, verifies exact header parity (raising
    ``ValueError`` on schema drift) and rejects duplicate ``experiment_id`` values
    (both against existing rows and within ``records``) unless
    ``allow_duplicate_id=True`` before writing anything. Writes atomically via
    ``tempfile.mkstemp`` in the target directory followed by ``os.replace``.
    """
    if not records:
        raise ValueError("records must be non-empty")

    target = Path(log_path)
    existing_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    if target.exists():
        if not target.is_file():
            raise ValueError(f"Experiments log path is not a regular file: {target}")
        with target.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            _validate_csv_header(
                list(reader.fieldnames) if reader.fieldnames is not None else None,
                target,
            )
            for row_num, raw_row in enumerate(reader, start=2):
                if None in raw_row or any(val is None for val in raw_row.values()):
                    raise ValueError(
                        f"Malformed CSV row {row_num} in {target}: column count mismatch"
                    )
                clean_row = {col: raw_row[col] for col in EXPERIMENTS_LOG_COLUMNS}
                seen_ids.add(clean_row["experiment_id"])
                existing_rows.append(clean_row)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)

    new_rows: list[dict[str, str]] = []
    for record in records:
        if not allow_duplicate_id and record.experiment_id in seen_ids:
            raise ValueError(
                f"Duplicate experiment_id {record.experiment_id!r} already exists in {target}; "
                "pass allow_duplicate_id=True only if intentionally logging a repeated ID"
            )
        seen_ids.add(record.experiment_id)
        new_rows.append(record.to_csv_row())

    all_rows = [*existing_rows, *new_rows]

    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.stem}.",
        suffix=".csv.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=EXPERIMENTS_LOG_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(all_rows)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return target


def append_experiment_record(
    record: ExperimentRecord,
    log_path: Path = Path("experiments_log.csv"),
    *,
    allow_duplicate_id: bool = False,
) -> Path:
    """Atomically append ``record`` to ``log_path`` with strict schema and duplicate-ID guards.

    Delegates to :func:`append_experiment_records` for single-record atomic appends.
    """
    return append_experiment_records(
        (record,),
        log_path=log_path,
        allow_duplicate_id=allow_duplicate_id,
    )


def load_experiments_log(log_path: Path = Path("experiments_log.csv")) -> pl.DataFrame:
    """Validate the 26-column header and load ``experiments_log.csv`` into a typed Polars frame."""
    target = Path(log_path)
    if not target.exists():
        raise FileNotFoundError(f"Experiments log does not exist: {target}")
    if not target.is_file():
        raise ValueError(f"Experiments log path is not a regular file: {target}")

    with target.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
    _validate_csv_header(header, target)

    frame = pl.read_csv(target, schema=EXPERIMENTS_LOG_POLARS_SCHEMA)
    return frame.with_columns(pl.col("notes").fill_null(""))


def count_dsr_trials(
    log_path: Path = Path("experiments_log.csv"),
    *,
    venue: str | None = None,
    exclude_baselines: bool = True,
) -> int:
    """Return the honest trial count ``N`` recorded in ``log_path`` for Deflated Sharpe Ratio.

    By default (``exclude_baselines=True``), ``stage='baseline'`` market reference
    entries are excluded so ``N`` counts only modeling, CV, ablation, final-fit,
    backtest, and live variants. Pass ``venue`` to filter to a single venue.
    """
    if venue is not None and venue not in VALID_EXPERIMENT_VENUES:
        raise ValueError(f"venue must be one of {sorted(VALID_EXPERIMENT_VENUES)}, got {venue!r}")

    frame = load_experiments_log(log_path)
    if venue is not None:
        frame = frame.filter(pl.col("venue") == venue)
    if exclude_baselines:
        frame = frame.filter(pl.col("stage") != "baseline")
    return int(frame.height)
