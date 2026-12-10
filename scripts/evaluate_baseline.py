"""CLI runner for separate Polymarket and Kalshi raw market-midpoint baseline evaluation.

Loads the Week 3 point-in-time historical backfill Parquets via DuckDB
(optionally downloading ``historical/{polymarket,kalshi}_v1.parquet`` from the
public Hugging Face Dataset), verifies anti-leakage guards, resolves
``event_id`` clusters safely, evaluates calibration metrics with event-level
cluster-bootstrap CIs, appends the two baseline entries to
``experiments_log.csv``, and renders bin-by-bin reliability curves to
``reports/week4_baseline_reliability.md``.

Run with:
    uv run python scripts/evaluate_baseline.py --download-hf
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from huggingface_hub import hf_hub_download

from pm_quant.evaluation import (
    DEFAULT_LOG_LOSS_EPS,
    CalibrationSummary,
    ExperimentRecord,
    ReliabilityCurve,
    append_experiment_records,
    brier_skill_score,
    evaluate_calibration,
    experiment_record_from_summary,
    resolve_cluster_ids,
    resolve_git_sha,
)
from pm_quant.ingest.backfill_guards import assert_no_leakage_columns
from pm_quant.ingest.hf_sync import (
    DEFAULT_HF_HISTORICAL_PREFIX,
    HF_DATASET_REPO_ENV,
    HF_TOKEN_ENV,
)
from pm_quant.ingest.historical_schema import read_historical_duckdb

BaselineVenue = Literal["polymarket", "kalshi"]

DEFAULT_HF_DATASET_REPO: Final[str] = "Nicoferro17/prediction-market-calibration"
DEFAULT_DATA_DIR: Final[Path] = Path("data/historical")
DEFAULT_LOG_PATH: Final[Path] = Path("experiments_log.csv")
DEFAULT_REPORT_PATH: Final[Path] = Path("reports/week4_baseline_reliability.md")
DATASET_VERSION: Final[str] = "historical_v1"
BASELINE_MODEL_NAME: Final[str] = "market_mid_raw"
BASELINE_MODEL_FAMILY: Final[str] = "market_baseline"
VENUES: Final[tuple[BaselineVenue, ...]] = ("polymarket", "kalshi")


@dataclass(frozen=True, slots=True)
class VenueBaselineEvaluation:
    """Evaluated baseline calibration bundle for a single prediction-market venue."""

    venue: BaselineVenue
    parquet_path: Path
    experiment_id: str
    summary: CalibrationSummary
    brier_skill_score: float | None
    record: ExperimentRecord


def resolve_hf_repo_id(override: str | None = None) -> str:
    """Resolve the Hugging Face Dataset repository ID from override, env var, or default."""
    if override is not None and override.strip():
        return override.strip()
    env_val = os.environ.get(HF_DATASET_REPO_ENV, "").strip()
    return env_val if env_val else DEFAULT_HF_DATASET_REPO


def ensure_historical_parquet(
    venue: BaselineVenue,
    data_dir: Path,
    *,
    download_hf: bool,
    repo_id: str | None = None,
    downloader: Callable[..., str] | None = None,
) -> Path:
    """Return local path to ``<venue>_v1.parquet``, downloading from HF if requested and absent."""
    target_path = Path(data_dir) / f"{venue}_v1.parquet"
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    if not download_hf:
        raise FileNotFoundError(
            f"Historical Parquet not found at {target_path}. "
            "Pass --download-hf to fetch it from Hugging Face Datasets."
        )

    resolved_repo = resolve_hf_repo_id(repo_id)
    remote_filename = f"{DEFAULT_HF_HISTORICAL_PREFIX}/{venue}_v1.parquet"
    raw_token = os.environ.get(HF_TOKEN_ENV, "").strip()
    token: str | None = raw_token if raw_token else None

    dl_fn = hf_hub_download if downloader is None else downloader
    cached_path = Path(
        dl_fn(
            repo_id=resolved_repo,
            filename=remote_filename,
            repo_type="dataset",
            token=token,
        )
    )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent,
        prefix=f".{target_path.stem}.",
        suffix=".parquet.tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(cached_path, tmp_path)
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return target_path


def evaluate_venue_baseline(
    venue: BaselineVenue,
    parquet_path: Path,
    *,
    n_bins: int = 10,
    n_resamples: int = 2000,
    seed: int = 42,
    git_sha: str | None = None,
    timestamp_utc: datetime | None = None,
) -> VenueBaselineEvaluation:
    """Load, verify, and evaluate raw market-midpoint calibration for a single venue."""
    frame = read_historical_duckdb(parquet_path)
    assert_no_leakage_columns(frame)

    if frame.height == 0:
        raise ValueError(f"Historical dataset {parquet_path} contains 0 rows")

    observed_venues = sorted(str(v) for v in frame["venue"].unique().to_list())
    if observed_venues != [venue]:
        raise ValueError(
            f"Expected strictly venue {venue!r} in {parquet_path}, found {observed_venues!r}"
        )

    cluster_ids = resolve_cluster_ids(
        frame["event_id"],
        market_ids=frame["market_id"],
        venues=frame["venue"],
    )
    y_series = frame["outcome_y"]
    p_series = frame["p_mkt"]

    summary = evaluate_calibration(
        y_series,
        p_series,
        cluster_ids,
        n_bins=n_bins,
        n_resamples=n_resamples,
        seed=seed,
        eps=DEFAULT_LOG_LOSS_EPS,
    )

    bss: float | None
    if summary.murphy_uniform.uncertainty > 0.0:
        bss = brier_skill_score(y_series, p_series)
    else:
        bss = None

    experiment_id = f"baseline_market_mid_{venue}_v1"
    record = experiment_record_from_summary(
        experiment_id=experiment_id,
        stage="baseline",
        venue=venue,
        model_name=BASELINE_MODEL_NAME,
        model_family=BASELINE_MODEL_FAMILY,
        dataset_version=DATASET_VERSION,
        summary=summary,
        git_sha=git_sha,
        params={
            "eps": DEFAULT_LOG_LOSS_EPS,
            "n_bins": n_bins,
            "n_resamples": n_resamples,
            "seed": seed,
        },
        sharpe_oos=None,
        notes=(
            f"Raw point-in-time p_mkt baseline on {parquet_path.name} "
            f"(N={summary.n_obs}, clusters={summary.n_clusters})."
        ),
        timestamp_utc=timestamp_utc,
    )

    return VenueBaselineEvaluation(
        venue=venue,
        parquet_path=parquet_path,
        experiment_id=experiment_id,
        summary=summary,
        brier_skill_score=bss,
        record=record,
    )


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _fmt_p_value(val: float | None) -> str:
    if val is None:
        return "N/A (degenerate)"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _render_reliability_table(curve: ReliabilityCurve) -> list[str]:
    header = (
        "| Bin | Interval | Count | Weight | Mean Pred (`p̄`) | "
        "Empirical Freq (`ō`) | Signed Gap (`ō - p̄`) | Abs Gap | Bin SE |"
    )
    lines = [
        header,
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    last_idx = len(curve.bins) - 1
    for idx, b in enumerate(curve.bins):
        is_closed_right = idx == last_idx if curve.strategy == "quantile" else b.upper_edge >= 1.0
        right_bracket = "]" if is_closed_right else ")"
        interval = f"[{b.lower_edge:.3f}, {b.upper_edge:.3f}{right_bracket}"
        signed_gap = b.empirical_freq - b.mean_pred
        lines.append(
            f"| {b.bin_index} | `{interval}` | {b.count} | {b.weight:.4f} | "
            f"{b.mean_pred:.4f} | {b.empirical_freq:.4f} | {signed_gap:+.4f} | "
            f"{b.abs_gap:.4f} | {b.std_err:.4f} |"
        )
    return lines


def render_baseline_report(
    evaluations: Sequence[VenueBaselineEvaluation],
    *,
    n_bins: int,
    n_resamples: int,
    seed: int,
    git_sha: str,
) -> str:
    """Render the Markdown baseline reliability report for Polymarket and Kalshi."""
    summary_header = (
        "| Venue | Markets (`N`) | Event Clusters (`G`) | Base Rate (`ō`) | "
        "Brier Score (95% CI) | BSS vs Clim. | Log-Loss nats (95% CI) | "
        "ECE Uniform (95% CI) | ECE Quantile (95% CI) | MCE (Unif.) | "
        "RMSCE (Unif.) | Spiegelhalter `z` (`p`) |"
    )
    murphy_header = (
        "| Venue | Strategy | Brier Score | Reliability (`REL`) | "
        "Resolution (`RES`) | Uncertainty (`UNC`) | "
        "Within-Bin Residual (`WBR`) | Non-Empty Bins |"
    )
    lines: list[str] = [
        "# Week 4 Baseline Calibration & Reliability Curves (Polymarket vs. Kalshi)",
        "",
        (
            f"- **Dataset**: `{DATASET_VERSION}` (point-in-time historical backfill, "
            "evaluated separately per venue; never pooled)"
        ),
        (
            f"- **Baseline model**: `{BASELINE_MODEL_NAME}` (`{BASELINE_MODEL_FAMILY}`, "
            "raw point-in-time `p_mkt`)"
        ),
        (
            f"- **Parameters**: `n_bins={n_bins}`, `n_resamples={n_resamples}`, "
            f"`seed={seed}`, `eps={DEFAULT_LOG_LOSS_EPS:.0e}`, `git_sha={git_sha}`"
        ),
        "",
        "## Venue Summary Metrics (Event-Level Cluster-Bootstrap 95% CIs)",
        "",
        summary_header,
        "|:---|---:|---:|---:|:---|---:|:---|:---|:---|---:|---:|:---|",
    ]

    for ev in evaluations:
        s = ev.summary
        sp = s.spiegelhalter
        sp_str = (
            "degenerate" if sp.is_degenerate else f"{sp.z_stat:+.3f} (p={_fmt_p_value(sp.p_value)})"
        )
        brier_cell = f"{s.brier.estimate:.4f} [{s.brier.ci_low:.4f}, {s.brier.ci_high:.4f}]"
        ll_cell = f"{s.log_loss.estimate:.4f} [{s.log_loss.ci_low:.4f}, {s.log_loss.ci_high:.4f}]"
        ece_u_cell = (
            f"{s.ece_uniform.estimate:.4f} "
            f"[{s.ece_uniform.ci_low:.4f}, {s.ece_uniform.ci_high:.4f}]"
        )
        ece_q_cell = (
            f"{s.ece_quantile.estimate:.4f} "
            f"[{s.ece_quantile.ci_low:.4f}, {s.ece_quantile.ci_high:.4f}]"
        )
        lines.append(
            f"| **{ev.venue}** | {s.n_obs} | {s.n_clusters} | "
            f"{s.murphy_uniform.base_rate:.4f} | {brier_cell} | "
            f"{_fmt_float(ev.brier_skill_score, 4)} | {ll_cell} | "
            f"{ece_u_cell} | {ece_q_cell} | "
            f"{s.reliability_uniform.mce:.4f} | {s.reliability_uniform.rmsce:.4f} | "
            f"{sp_str} |"
        )

    lines.extend(
        [
            "",
            f"## Murphy Brier Decomposition (Uniform {n_bins}-Bin & Exact)",
            "",
            murphy_header,
            "|:---|:---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ev in evaluations:
        for decomp in (ev.summary.murphy_uniform, ev.summary.murphy_exact):
            lines.append(
                f"| **{ev.venue}** | `{decomp.strategy}` | {decomp.brier_score:.6f} | "
                f"{decomp.reliability:.6f} | {decomp.resolution:.6f} | "
                f"{decomp.uncertainty:.6f} | {decomp.within_bin_residual:+.6f} | "
                f"{decomp.n_non_empty_bins} |"
            )

    for ev in evaluations:
        ru = ev.summary.reliability_uniform
        rq = ev.summary.reliability_quantile
        venue_heading = (
            f"## {ev.venue.capitalize()} — Reliability Curves "
            f"(`N={ev.summary.n_obs}`, `G={ev.summary.n_clusters}`)"
        )
        unif_heading = (
            f"### Uniform Binning (`n_bins={n_bins}`, "
            f"ECE={ru.ece:.4f}, MCE={ru.mce:.4f}, RMSCE={ru.rmsce:.4f})"
        )
        quant_heading = (
            f"### Quantile Binning (`n_bins={n_bins}`, "
            f"ECE={rq.ece:.4f}, MCE={rq.mce:.4f}, RMSCE={rq.rmsce:.4f})"
        )
        lines.extend(
            [
                "",
                venue_heading,
                "",
                unif_heading,
                "",
                *_render_reliability_table(ru),
                "",
                quant_heading,
                "",
                *_render_reliability_table(rq),
            ]
        )

    lines.extend(
        [
            "",
            "## Methodological Notes",
            "",
            (
                "- All confidence intervals use event-level cluster-bootstrap resampling "
                "grouped by normalized `event_id` (with unique singleton keys for markets "
                "lacking an `event_id`)."
            ),
            (
                "- The Spiegelhalter (1986) `z`-test assumes conditional independence of "
                "`y_i | p_i`; interpret alongside the cluster-bootstrap CIs where "
                "multi-bracket events share an `event_id`."
            ),
            (
                "- Entries logged to `experiments_log.csv` carry `stage='baseline'` and "
                "are excluded by default from research trial count `N` in "
                "`count_dsr_trials(exclude_baselines=True)`."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_text_atomic(path: Path, content: str) -> Path:
    """Atomically write UTF-8 text to ``path`` via temporary file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.stem}.",
        suffix=".md.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for baseline calibration evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate raw point-in-time market midpoint calibration separately on "
            "Polymarket and Kalshi historical Parquets."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing polymarket_v1.parquet and kalshi_v1.parquet.",
    )
    parser.add_argument(
        "--download-hf",
        action="store_true",
        help=(
            "Download missing historical/{polymarket,kalshi}_v1.parquet files from "
            "Hugging Face Datasets (uses HF_DATASET_REPO if set)."
        ),
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="Target path for experiments_log.csv (default: experiments_log.csv).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output Markdown path for baseline reliability curves.",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=10,
        help="Number of bins for Murphy decomposition and reliability curves (default: 10).",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=2000,
        help="Cluster-bootstrap resamples per metric (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for cluster-bootstrap (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print baseline metrics without writing CSV or report.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    downloader: Callable[..., str] | None = None,
) -> int:
    """CLI entrypoint returning exit code 0 on success."""
    args = build_parser().parse_args(argv)
    git_sha = resolve_git_sha()
    run_ts = datetime.now(UTC)

    evaluations: list[VenueBaselineEvaluation] = []
    for venue in VENUES:
        parquet_path = ensure_historical_parquet(
            venue,
            args.data_dir,
            download_hf=args.download_hf,
            downloader=downloader,
        )
        ev = evaluate_venue_baseline(
            venue,
            parquet_path,
            n_bins=args.n_bins,
            n_resamples=args.n_resamples,
            seed=args.seed,
            git_sha=git_sha,
            timestamp_utc=run_ts,
        )
        evaluations.append(ev)

    for ev in evaluations:
        s = ev.summary
        sp = s.spiegelhalter
        sp_txt = "degenerate" if sp.is_degenerate else f"z={sp.z_stat:+.3f}, p={sp.p_value:.4g}"
        ll_ci = s.log_loss
        print(
            f"[{ev.venue}] N={s.n_obs} clusters={s.n_clusters} | "
            f"Brier={s.brier.estimate:.4f} [{s.brier.ci_low:.4f}, {s.brier.ci_high:.4f}] | "
            f"LogLoss={ll_ci.estimate:.4f} [{ll_ci.ci_low:.4f}, {ll_ci.ci_high:.4f}] | "
            f"ECE_unif={s.ece_uniform.estimate:.4f} ECE_quant={s.ece_quantile.estimate:.4f} | "
            f"Spiegelhalter({sp_txt})"
        )

    if args.dry_run:
        print("Dry run enabled: skipped writing experiments_log.csv and reliability report.")
        return 0

    append_experiment_records(
        [ev.record for ev in evaluations],
        log_path=args.log_path,
        allow_duplicate_id=False,
    )

    report_md = render_baseline_report(
        evaluations,
        n_bins=args.n_bins,
        n_resamples=args.n_resamples,
        seed=args.seed,
        git_sha=git_sha,
    )
    write_text_atomic(args.report_path, report_md)
    print(f"Wrote {len(evaluations)} baseline records to {args.log_path} and {args.report_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
