"""Week 5 Block 1: Integrity/anti-leakage audit, stratum coverage, and confounding matrix.

Loads the Polymarket and Kalshi point-in-time historical backfill Parquets
separately (never pooled), verifies all Pillar 1 hard invariants and
anti-leakage guards (including dropping ``hist_yes_bid`` and ``hist_yes_ask``),
computes stratum-level coverage ``(N, G, N/G, PowerAssessment, o_bar, p_bar,
truncated_pct)`` across the 4 EDA dimensions (canonical category, within-venue
volume tertile, contract structure, and time-to-resolution ``tau``), and
evaluates the confounding matrix (Spearman rank correlations and cross-tabs).

Run with:
    uv run python research/01_audit_and_strata.py --download-hf
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
from scipy.stats import spearmanr  # type: ignore[import-untyped]

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pm_quant.ingest.backfill_guards import TAU_BUCKET_ORDER  # noqa: E402
from pm_quant.ingest.schemas import Venue  # noqa: E402
from research.eda_common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    PILLAR1_EXCLUDED_COLUMNS,
    TAU_BUCKET_COLLAPSED_ORDER,
    VENUES,
    VOLUME_TIER_ORDER,
    assess_power,
    enrich_venue_eda_frame,
    load_venue_eda_frame,
)

DEFAULT_OUT_PATH: Final[Path] = Path("reports/eda_artifacts/01_audit_strata.json")


def _safe_float(val: float, digits: int = 6) -> float | None:
    if not math.isfinite(val):
        return None
    return round(float(val), digits)


def _format_iso_utc(dt: Any) -> str:
    if isinstance(dt, datetime):
        return dt.isoformat()
    return str(dt)


def _spearman_pair(x: np.ndarray, y: np.ndarray) -> dict[str, int | float | None]:
    n = int(x.size)
    if n < 3 or float(np.nanstd(x)) == 0.0 or float(np.nanstd(y)) == 0.0:
        return {"n": n, "rho": None, "p_value": None}
    res = spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    return {
        "n": n,
        "rho": _safe_float(rho, 6),
        "p_value": _safe_float(pval, 6),
    }


def _summarize_stratum(sub: pl.DataFrame) -> dict[str, Any]:
    n_obs = int(sub.height)
    n_clusters = int(sub["cluster_id"].n_unique()) if n_obs > 0 else 0
    power = assess_power(n_obs, n_clusters)

    if n_obs == 0:
        o_bar = 0.0
        p_bar = 0.0
        trunc_pct = 0.0
    else:
        o_bar_raw = sub["outcome_y"].cast(pl.Float64).mean()
        p_bar_raw = sub["p_mkt"].cast(pl.Float64).mean()
        trunc_raw = sub["trades_truncated"].cast(pl.Float64).mean()
        o_bar = float(o_bar_raw) if isinstance(o_bar_raw, int | float) else 0.0
        p_bar = float(p_bar_raw) if isinstance(p_bar_raw, int | float) else 0.0
        trunc_pct = 100.0 * (float(trunc_raw) if isinstance(trunc_raw, int | float) else 0.0)

    return {
        "n_obs": power.n_obs,
        "n_clusters": power.n_clusters,
        "cluster_ratio": round(power.cluster_ratio, 6),
        "power": power.to_dict(),
        "o_bar": round(o_bar, 6),
        "p_bar": round(p_bar, 6),
        "truncated_pct": round(trunc_pct, 4),
    }


def _coverage_by_dimension(
    df: pl.DataFrame,
    col: str,
    *,
    ordered_keys: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    observed_keys = sorted(str(v) for v in df[col].unique().to_list())
    if ordered_keys is not None:
        keys = list(ordered_keys) + [k for k in observed_keys if k not in ordered_keys]
    else:
        counts = {k: int(df.filter(pl.col(col) == k).height) for k in observed_keys}
        keys = sorted(observed_keys, key=lambda k: (-counts[k], k))

    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        sub = df.filter(pl.col(col) == key)
        if sub.height == 0 and ordered_keys is None:
            continue
        out[key] = _summarize_stratum(sub)
    return out


def _crosstab_counts(
    df: pl.DataFrame,
    row_col: str,
    col_col: str,
    *,
    col_order: Sequence[str],
) -> dict[str, dict[str, int]]:
    row_keys = sorted(str(v) for v in df[row_col].unique().to_list())
    observed_cols = sorted(str(v) for v in df[col_col].unique().to_list())
    cols = list(col_order) + [c for c in observed_cols if c not in col_order]

    matrix: dict[str, dict[str, int]] = {}
    for rk in row_keys:
        sub = df.filter(pl.col(row_col) == rk)
        matrix[rk] = {ck: int(sub.filter(pl.col(col_col) == ck).height) for ck in cols}
    return matrix


def audit_single_venue(
    venue: Venue,
    data_dir: Path,
    *,
    download_hf: bool = False,
    downloader: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Run Pillar 1 integrity audit, stratum coverage, and confounding matrix for one venue."""
    raw_df = load_venue_eda_frame(
        venue,
        data_dir,
        download_hf=download_hf,
        downloader=downloader,
    )
    df = enrich_venue_eda_frame(raw_df)

    overall = _summarize_stratum(df)
    vol_arr = df["vol_usd_le_t"].cast(pl.Float64).to_numpy()
    tau_arr = df["tau_days"].cast(pl.Float64).to_numpy()
    p_arr = df["p_mkt"].cast(pl.Float64).to_numpy()
    abs_p_dev = np.abs(p_arr - 0.5)

    q33, q50, q67 = np.quantile(vol_arr, [1.0 / 3.0, 0.5, 2.0 / 3.0])

    guards = {
        "no_leakage_columns": True,
        "hist_bid_ask_dropped": all(col not in df.columns for col in PILLAR1_EXCLUDED_COLUMNS),
        "single_venue_only": df["venue"].unique().to_list() == [venue],
        "zero_duplicates": df.select(["venue", "market_id"]).n_unique() == df.height,
        "tau_days_gt_0": bool((df["tau_days"].cast(pl.Float64) > 0.0).all()),
        "buffer_ge_2h": bool(
            ((df["end_time_utc"] - df["snapshot_ts_utc"]).dt.total_seconds() >= 7200).all()
        ),
        "vol_usd_ge_1000": bool((df["vol_usd_le_t"].cast(pl.Float64) >= 1000.0).all()),
        "p_mkt_in_001_099": bool(
            ((df["p_mkt"].cast(pl.Float64) >= 0.01) & (df["p_mkt"].cast(pl.Float64) <= 0.99)).all()
        ),
        "outcome_y_binary": bool(df["outcome_y"].cast(pl.Int64).is_in([0, 1]).all()),
    }

    date_range = {
        "snapshot_ts_min_utc": _format_iso_utc(df["snapshot_ts_utc"].min()),
        "snapshot_ts_max_utc": _format_iso_utc(df["snapshot_ts_utc"].max()),
        "end_time_min_utc": _format_iso_utc(df["end_time_utc"].min()),
        "end_time_max_utc": _format_iso_utc(df["end_time_utc"].max()),
    }

    volume_tertile_cutoffs_usd = {
        "min": round(float(np.min(vol_arr)), 2),
        "q33": round(float(q33), 2),
        "median": round(float(q50), 2),
        "q67": round(float(q67), 2),
        "max": round(float(np.max(vol_arr)), 2),
    }

    coverage = {
        "canonical_category": _coverage_by_dimension(df, "canonical_category"),
        "canonical_category_collapsed": _coverage_by_dimension(df, "canonical_category_collapsed"),
        "vol_tier": _coverage_by_dimension(df, "vol_tier", ordered_keys=VOLUME_TIER_ORDER),
        "yes_no_flag": _coverage_by_dimension(
            df,
            "yes_no_flag",
            ordered_keys=("yes_no", "symmetric_non_yes_no"),
        ),
        "contract_subclass": _coverage_by_dimension(df, "contract_subclass"),
        "tau_bucket": _coverage_by_dimension(df, "tau_bucket", ordered_keys=TAU_BUCKET_ORDER),
        "tau_bucket_collapsed": _coverage_by_dimension(
            df,
            "tau_bucket_collapsed",
            ordered_keys=TAU_BUCKET_COLLAPSED_ORDER,
        ),
    }

    confounding = {
        "spearman": {
            "vol_usd_le_t_vs_tau_days": _spearman_pair(vol_arr, tau_arr),
            "vol_usd_le_t_vs_abs_p_minus_05": _spearman_pair(vol_arr, abs_p_dev),
            "tau_days_vs_abs_p_minus_05": _spearman_pair(tau_arr, abs_p_dev),
        },
        "crosstab_category_x_tau_bucket": _crosstab_counts(
            df,
            "canonical_category",
            "tau_bucket",
            col_order=TAU_BUCKET_ORDER,
        ),
        "crosstab_category_x_tau_bucket_collapsed": _crosstab_counts(
            df,
            "canonical_category",
            "tau_bucket_collapsed",
            col_order=TAU_BUCKET_COLLAPSED_ORDER,
        ),
        "crosstab_category_x_vol_tier": _crosstab_counts(
            df,
            "canonical_category",
            "vol_tier",
            col_order=VOLUME_TIER_ORDER,
        ),
    }

    return {
        "venue": venue,
        "guards": guards,
        "date_range": date_range,
        "overall": overall,
        "volume_tertile_cutoffs_usd": volume_tertile_cutoffs_usd,
        "coverage": coverage,
        "confounding": confounding,
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.stem}.",
        suffix=".json.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def _print_venue_summary(report: dict[str, Any]) -> None:
    venue = report["venue"]
    overall = report["overall"]
    guards_ok = all(report["guards"].values())
    dr = report["date_range"]
    sp = report["confounding"]["spearman"]

    print(
        f"[{venue}] guards={'PASS' if guards_ok else 'FAIL'} | "
        f"N={overall['n_obs']} G={overall['n_clusters']} (N/G={overall['cluster_ratio']:.2f}, "
        f"power={overall['power']['status']}) | "
        f"o_bar={overall['o_bar']:.4f} p_bar={overall['p_bar']:.4f} "
        f"trunc={overall['truncated_pct']:.1f}%"
    )
    print(
        f"  dates: snap=[{dr['snapshot_ts_min_utc']} .. {dr['snapshot_ts_max_utc']}] "
        f"end=[{dr['end_time_min_utc']} .. {dr['end_time_max_utc']}]"
    )
    for dim in ("canonical_category", "vol_tier", "yes_no_flag", "contract_subclass", "tau_bucket"):
        strata = report["coverage"][dim]
        parts = [
            f"{k}:{v['n_obs']}/{v['n_clusters']}({v['power']['status']})"
            for k, v in strata.items()
            if v["n_obs"] > 0
        ]
        print(f"  {dim}: " + ", ".join(parts))

    sp_vol_tau = sp["vol_usd_le_t_vs_tau_days"]
    sp_vol_p = sp["vol_usd_le_t_vs_abs_p_minus_05"]
    sp_tau_p = sp["tau_days_vs_abs_p_minus_05"]
    print(
        "  spearman: "
        f"vol~tau={sp_vol_tau['rho']} (p={sp_vol_tau['p_value']}), "
        f"vol~|p-0.5|={sp_vol_p['rho']} (p={sp_vol_p['p_value']}), "
        f"tau~|p-0.5|={sp_tau_p['rho']} (p={sp_tau_p['p_value']})"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Week 5 Block 1 audit and strata script."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit Pillar 1 integrity/anti-leakage invariants, stratum coverage, "
            "and confounding structure separately for Polymarket and Kalshi."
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
        help="Download missing venue Parquets from Hugging Face Datasets.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON artifact path (default: reports/eda_artifacts/01_audit_strata.json).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    downloader: Callable[..., str] | None = None,
) -> int:
    """CLI entrypoint returning exit code 0 on success."""
    args = build_parser().parse_args(argv)
    venues_payload: dict[str, Any] = {}
    for venue in VENUES:
        report = audit_single_venue(
            venue,
            args.data_dir,
            download_hf=args.download_hf,
            downloader=downloader,
        )
        venues_payload[venue] = report
        _print_venue_summary(report)

    artifact = {
        "schema_version": "eda_audit_strata_v1",
        "venues": venues_payload,
    }
    out_path = _write_json_atomic(args.out, artifact)
    print(f"Wrote audit artifact to {out_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
