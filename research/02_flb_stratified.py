"""Week 5 Block 2: Empirical stratified favorite-longshot bias (FLB) & YES/NO symmetry analysis.

Evaluates Polymarket and Kalshi strictly separately (never pooled) using the
Pillar 1 sanitized historical backfill frames from ``research/eda_common.py``
and the statistical scoring / cluster-bootstrap primitives in
``pm_quant.evaluation``.

Never reads or mutates ``experiments_log.csv`` (preserving ``count_dsr_trials() == 0``).

Run with:
    uv run python research/02_flb_stratified.py --download-hf
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import statsmodels.api as sm  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.special import logit  # type: ignore[import-untyped]
from scipy.stats import norm  # type: ignore[import-untyped]
from statsmodels.tools.sm_exceptions import (  # type: ignore[import-untyped]
    ConvergenceWarning,
    PerfectSeparationError,
    PerfectSeparationWarning,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pm_quant.evaluation import (  # noqa: E402
    DEFAULT_LOG_LOSS_EPS,
    BootstrapCI,
    ClusterIdInput,
    ForecastInput,
    MurphyDecomposition,
    ReliabilityCurve,
    brier_skill_score,
    cluster_bootstrap_metric,
    evaluate_calibration,
    resolve_cluster_ids,
    validate_binary_forecasts,
)
from pm_quant.ingest.backfill_guards import TAU_BUCKET_ORDER  # noqa: E402
from pm_quant.ingest.schemas import Venue  # noqa: E402
from research.eda_common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    SMALL_CATEGORY_LABEL,
    VENUES,
    VOLUME_TIER_ORDER,
    assess_power,
    assign_venue_volume_tertiles,
    enrich_venue_eda_frame,
    load_venue_eda_frame,
)

DEFAULT_OUT_PATH: Final[Path] = Path("reports/eda_artifacts/02_flb_stratified.json")
SUPPRESSED_POWER_NOTE: Final[str] = "Suppressed: insufficient sample/clusters"
LOW_POWER_NOTE: Final[str] = "Low power: interpret with caution (N < 30 or G < 20)"
GLM_MIN_CLUSTERS: Final[int] = 20
GLM_CLIP_EPS: Final[float] = 1e-6
GLM_MAX_ABS_COEF: Final[float] = 50.0
POLYMARKET_SMALL_CAT_MAX_N: Final[int] = 10

PROBABILITY_ZONES: Final[tuple[tuple[str, float, float, bool, str], ...]] = (
    ("longshot_yes", 0.01, 0.20, False, "[0.01, 0.20)"),
    ("mid_low", 0.20, 0.50, False, "[0.20, 0.50)"),
    ("mid_high", 0.50, 0.80, False, "[0.50, 0.80)"),
    ("favorite_yes", 0.80, 0.99, True, "[0.80, 0.99]"),
)

TAIL_INTERVAL_LOW: Final[float] = 0.60
TAIL_INTERVAL_HIGH: Final[float] = 0.90
TAIL_INTERVAL_LABEL: Final[str] = "[0.60, 0.90)"


def _safe_float(val: float | None, digits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _safe_pvalue(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return float(val)


def _signed_bias_metric(y: NDArray[np.float64], p: NDArray[np.float64]) -> float:
    """Mean signed calibration gap ``mean(y - p)`` (empirical frequency minus market price)."""
    return float(np.mean(y - p))


def _serialize_ci(ci: BootstrapCI) -> dict[str, Any]:
    return {
        "estimate": _safe_float(ci.estimate, 6),
        "bootstrap_mean": _safe_float(ci.bootstrap_mean, 6),
        "std_error": _safe_float(ci.std_error, 6),
        "ci_low": _safe_float(ci.ci_low, 6),
        "ci_high": _safe_float(ci.ci_high, 6),
        "confidence_level": ci.confidence_level,
        "n_obs": ci.n_obs,
        "n_clusters": ci.n_clusters,
        "n_resamples": ci.n_resamples,
        "seed": ci.seed,
    }


def _serialize_murphy(decomp: MurphyDecomposition) -> dict[str, Any]:
    return {
        "brier_score": _safe_float(decomp.brier_score, 6),
        "reliability": _safe_float(decomp.reliability, 6),
        "resolution": _safe_float(decomp.resolution, 6),
        "uncertainty": _safe_float(decomp.uncertainty, 6),
        "within_bin_residual": _safe_float(decomp.within_bin_residual, 6),
        "n_non_empty_bins": decomp.n_non_empty_bins,
        "strategy": decomp.strategy,
    }


def _serialize_reliability_curve(curve: ReliabilityCurve) -> dict[str, Any]:
    return {
        "strategy": curve.strategy,
        "n_bins_requested": curve.n_bins_requested,
        "ece": _safe_float(curve.ece, 6),
        "mce": _safe_float(curve.mce, 6),
        "rmsce": _safe_float(curve.rmsce, 6),
        "bins": [
            {
                "bin_index": b.bin_index,
                "lower_edge": _safe_float(b.lower_edge, 6),
                "upper_edge": _safe_float(b.upper_edge, 6),
                "count": b.count,
                "weight": _safe_float(b.weight, 6),
                "mean_pred": _safe_float(b.mean_pred, 6),
                "empirical_freq": _safe_float(b.empirical_freq, 6),
                "signed_gap": _safe_float(b.empirical_freq - b.mean_pred, 6),
                "abs_gap": _safe_float(b.abs_gap, 6),
                "std_err": _safe_float(b.std_err, 6),
            }
            for b in curve.bins
        ],
    }


def _suppressed_glm_result(
    *,
    n_obs: int,
    n_clusters: int,
    separation_detected: bool,
    note: str,
) -> dict[str, Any]:
    return {
        "alpha": None,
        "alpha_se": None,
        "alpha_ci95": None,
        "p_alpha_eq_0": None,
        "beta": None,
        "beta_se": None,
        "beta_ci95": None,
        "wald_z_beta_eq_1": None,
        "p_beta_eq_1": None,
        "n_obs": n_obs,
        "n_clusters": n_clusters,
        "converged": False,
        "separation_detected": separation_detected,
        "exploratory_in_sample": True,
        "note": note,
    }


def fit_exploratory_logit_flb(
    y: ForecastInput,
    p: ForecastInput,
    cluster_ids: ClusterIdInput,
) -> dict[str, Any] | None:
    """Fit exploratory in-sample cluster-robust logit FLB regression ``y ~ 1 + logit(p)``.

    Only fitted when ``G >= 20`` unique clusters and ``0 < sum(y) < N``; returns
    ``None`` when either precondition is unmet. Computes ``x = logit(clip(p, 1e-6, 1 - 1e-6))``,
    fits ``statsmodels.api.GLM(y, [1, x], family=Binomial())`` with cluster-robust
    covariance (``cov_type='cluster'``), and tests ``H_0: alpha = 0`` (YES/NO symmetry)
    and ``H_0: beta = 1`` (absence of favorite-longshot slope distortion, two-sided Wald z).

    Cleanly detects complete/quasi-complete separation or non-convergence without
    raising or emitting NaN/Inf values.
    """
    y_arr, p_arr = validate_binary_forecasts(y, p)
    n_obs = int(y_arr.shape[0])

    resolved_ids = resolve_cluster_ids(cluster_ids)
    if len(resolved_ids) != n_obs:
        raise ValueError(
            f"cluster_ids length ({len(resolved_ids)}) must match y/p length ({n_obs})"
        )

    unique_clusters, group_codes = np.unique(
        np.asarray(resolved_ids, dtype=object), return_inverse=True
    )
    n_clusters = int(unique_clusters.shape[0])
    y_sum = int(np.sum(y_arr))

    if n_clusters < GLM_MIN_CLUSTERS or y_sum <= 0 or y_sum >= n_obs:
        return None

    p_clipped = np.clip(p_arr, GLM_CLIP_EPS, 1.0 - GLM_CLIP_EPS)
    x = np.asarray(logit(p_clipped), dtype=np.float64)

    if float(np.std(x)) <= 1e-12:
        return _suppressed_glm_result(
            n_obs=n_obs,
            n_clusters=n_clusters,
            separation_detected=False,
            note="Suppressed: degenerate constant logit(p) predictor",
        )

    # Exact 1D Albert-Anderson (1984) separation test: finite unique MLE exists iff
    # the intervals spanned by x[y==0] and x[y==1] strictly overlap in their interiors.
    x0 = x[y_arr == 0.0]
    x1 = x[y_arr == 1.0]
    if float(np.max(x0)) <= float(np.min(x1)) or float(np.max(x1)) <= float(np.min(x0)):
        return _suppressed_glm_result(
            n_obs=n_obs,
            n_clusters=n_clusters,
            separation_detected=True,
            note="Suppressed: complete or quasi-complete separation detected",
        )

    exog = np.column_stack([np.ones(n_obs, dtype=np.float64), x])
    separation_warned = False
    convergence_warned = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = sm.GLM(y_arr, exog, family=sm.families.Binomial())
            result = model.fit(cov_type="cluster", cov_kwds={"groups": group_codes})
        for w in caught:
            if issubclass(w.category, PerfectSeparationWarning):
                separation_warned = True
            if issubclass(w.category, ConvergenceWarning):
                convergence_warned = True
    except PerfectSeparationError:
        return _suppressed_glm_result(
            n_obs=n_obs,
            n_clusters=n_clusters,
            separation_detected=True,
            note="Suppressed: perfect separation error in Binomial GLM",
        )
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
        return _suppressed_glm_result(
            n_obs=n_obs,
            n_clusters=n_clusters,
            separation_detected=False,
            note=f"Suppressed: GLM fit failed ({type(exc).__name__})",
        )

    params = np.asarray(result.params, dtype=np.float64)
    bse = np.asarray(result.bse, dtype=np.float64)
    pvalues = np.asarray(result.pvalues, dtype=np.float64)
    conf_int = np.asarray(result.conf_int(alpha=0.05), dtype=np.float64)

    if separation_warned or not bool(getattr(result, "converged", True)) or convergence_warned:
        return _suppressed_glm_result(
            n_obs=n_obs,
            n_clusters=n_clusters,
            separation_detected=separation_warned,
            note=(
                "Suppressed: perfect separation warning in Binomial GLM"
                if separation_warned
                else "Suppressed: Binomial GLM did not converge"
            ),
        )

    alpha = float(params[0])
    beta = float(params[1])
    alpha_se = float(bse[0])
    beta_se = float(bse[1])
    alpha_ci_low = float(conf_int[0, 0])
    alpha_ci_high = float(conf_int[0, 1])
    beta_ci_low = float(conf_int[1, 0])
    beta_ci_high = float(conf_int[1, 1])
    p_alpha_eq_0 = float(pvalues[0])

    numeric_checks = (
        alpha,
        beta,
        alpha_se,
        beta_se,
        alpha_ci_low,
        alpha_ci_high,
        beta_ci_low,
        beta_ci_high,
        p_alpha_eq_0,
    )
    if (
        not all(math.isfinite(val) for val in numeric_checks)
        or alpha_se <= 0.0
        or beta_se <= 0.0
        or abs(alpha) >= GLM_MAX_ABS_COEF
        or abs(beta) >= GLM_MAX_ABS_COEF
    ):
        return _suppressed_glm_result(
            n_obs=n_obs,
            n_clusters=n_clusters,
            separation_detected=abs(alpha) >= GLM_MAX_ABS_COEF or abs(beta) >= GLM_MAX_ABS_COEF,
            note="Suppressed: non-finite or diverging GLM parameter/SE estimates",
        )

    wald_z_beta_eq_1 = float((beta - 1.0) / beta_se)
    p_beta_eq_1 = float(2.0 * norm.sf(abs(wald_z_beta_eq_1)))

    if not math.isfinite(wald_z_beta_eq_1) or not math.isfinite(p_beta_eq_1):
        return _suppressed_glm_result(
            n_obs=n_obs,
            n_clusters=n_clusters,
            separation_detected=False,
            note="Suppressed: non-finite Wald test for beta = 1",
        )

    return {
        "alpha": _safe_float(alpha, 6),
        "alpha_se": _safe_float(alpha_se, 6),
        "alpha_ci95": [_safe_float(alpha_ci_low, 6), _safe_float(alpha_ci_high, 6)],
        "p_alpha_eq_0": _safe_pvalue(p_alpha_eq_0),
        "beta": _safe_float(beta, 6),
        "beta_se": _safe_float(beta_se, 6),
        "beta_ci95": [_safe_float(beta_ci_low, 6), _safe_float(beta_ci_high, 6)],
        "wald_z_beta_eq_1": _safe_float(wald_z_beta_eq_1, 6),
        "p_beta_eq_1": _safe_pvalue(p_beta_eq_1),
        "n_obs": n_obs,
        "n_clusters": n_clusters,
        "converged": True,
        "separation_detected": False,
        "exploratory_in_sample": True,
        "note": None,
    }


def _resolve_df_clusters(df: pl.DataFrame) -> tuple[str, ...]:
    """Resolve non-empty event cluster IDs for ``df`` via ``resolve_cluster_ids()``."""
    event_col = "event_id" if "event_id" in df.columns else "cluster_id"
    if event_col not in df.columns:
        raise ValueError("DataFrame must contain an 'event_id' (or 'cluster_id') column")
    return resolve_cluster_ids(
        df[event_col],
        market_ids=df["market_id"] if "market_id" in df.columns else None,
        venues=df["venue"] if "venue" in df.columns else None,
    )


def evaluate_stratum(
    df: pl.DataFrame,
    *,
    seed: int = 42,
    n_resamples: int = 2000,
    include_glm: bool = True,
    include_reliability_curves: bool = False,
) -> dict[str, Any]:
    """Evaluate calibration diagnostics and power-gated inference for a single stratum.

    Resolves event clusters via ``resolve_cluster_ids()``, classifies statistical
    power with ``assess_power(N, G)`` (returning a ``PowerAssessment``), and always
    records ``N``, ``G``, ``cluster_ratio``, ``power_status``, ``o_bar``, ``p_bar``,
    and ``signed_bias = o_bar - p_bar``.

    When ``power_status == 'insufficient'`` (``N < 15`` or ``G < 10``), suppresses
    CIs, p-values, calibration summaries, and GLM estimates (setting them to ``None``)
    with ``note = 'Suppressed: insufficient sample/clusters'``.
    Otherwise selects ``n_bins = 10`` if ``N >= 100`` else ``n_bins = 5`` and calls
    ``evaluate_calibration()``, ``brier_skill_score()``, ``cluster_bootstrap_metric()``
    on ``mean(y - p)`` (95% CI), and (if ``include_glm``) ``fit_exploratory_logit_flb()``.
    """
    n_obs = int(df.height)
    if n_obs == 0:
        power = assess_power(0, 0)
        return {
            "N": power.n_obs,
            "G": power.n_clusters,
            "cluster_ratio": round(power.cluster_ratio, 6),
            "power_status": power.status,
            "o_bar": None,
            "p_bar": None,
            "signed_bias": None,
            "n_bins": None,
            "signed_bias_ci95": None,
            "brier": None,
            "brier_skill_score": None,
            "log_loss": None,
            "ece_uniform": None,
            "ece_quantile": None,
            "mce_uniform": None,
            "rmsce_uniform": None,
            "murphy_uniform": None,
            "murphy_exact": None,
            "spiegelhalter": None,
            "logit_flb": None,
            "note": SUPPRESSED_POWER_NOTE,
        }

    cluster_ids = _resolve_df_clusters(df)
    n_clusters = len(set(cluster_ids))
    power = assess_power(n_obs, n_clusters)

    y_arr, p_arr = validate_binary_forecasts(df["outcome_y"], df["p_mkt"])
    o_bar = float(np.mean(y_arr))
    p_bar = float(np.mean(p_arr))
    signed_bias = o_bar - p_bar

    base: dict[str, Any] = {
        "N": power.n_obs,
        "G": power.n_clusters,
        "cluster_ratio": round(power.cluster_ratio, 6),
        "power_status": power.status,
        "o_bar": _safe_float(o_bar, 6),
        "p_bar": _safe_float(p_bar, 6),
        "signed_bias": _safe_float(signed_bias, 6),
    }

    if power.status == "insufficient":
        base.update(
            {
                "n_bins": None,
                "signed_bias_ci95": None,
                "brier": None,
                "brier_skill_score": None,
                "log_loss": None,
                "ece_uniform": None,
                "ece_quantile": None,
                "mce_uniform": None,
                "rmsce_uniform": None,
                "murphy_uniform": None,
                "murphy_exact": None,
                "spiegelhalter": None,
                "logit_flb": None,
                "note": SUPPRESSED_POWER_NOTE,
            }
        )
        return base

    n_bins = 10 if n_obs >= 100 else 5
    summary = evaluate_calibration(
        y_arr,
        p_arr,
        cluster_ids,
        n_bins=n_bins,
        n_resamples=n_resamples,
        confidence_level=0.95,
        seed=seed,
        eps=DEFAULT_LOG_LOSS_EPS,
    )

    bss: float | None
    if summary.murphy_uniform.uncertainty > 0.0:
        bss = brier_skill_score(y_arr, p_arr)
    else:
        bss = None

    signed_bias_ci = cluster_bootstrap_metric(
        y_arr,
        p_arr,
        cluster_ids,
        _signed_bias_metric,
        n_resamples=n_resamples,
        confidence_level=0.95,
        seed=seed,
    )

    glm_result = fit_exploratory_logit_flb(y_arr, p_arr, cluster_ids) if include_glm else None

    sp = summary.spiegelhalter
    base.update(
        {
            "n_bins": n_bins,
            "signed_bias_ci95": _serialize_ci(signed_bias_ci),
            "brier": _serialize_ci(summary.brier),
            "brier_skill_score": _safe_float(bss, 6),
            "log_loss": _serialize_ci(summary.log_loss),
            "ece_uniform": _serialize_ci(summary.ece_uniform),
            "ece_quantile": _serialize_ci(summary.ece_quantile),
            "mce_uniform": _safe_float(summary.reliability_uniform.mce, 6),
            "rmsce_uniform": _safe_float(summary.reliability_uniform.rmsce, 6),
            "murphy_uniform": _serialize_murphy(summary.murphy_uniform),
            "murphy_exact": _serialize_murphy(summary.murphy_exact),
            "spiegelhalter": {
                "z_stat": _safe_float(sp.z_stat, 6) if not sp.is_degenerate else None,
                "p_value": _safe_pvalue(sp.p_value) if not sp.is_degenerate else None,
                "is_degenerate": sp.is_degenerate,
            },
            "logit_flb": glm_result,
            "note": LOW_POWER_NOTE if power.status == "low_power" else None,
        }
    )
    if include_reliability_curves:
        base["reliability_uniform"] = _serialize_reliability_curve(summary.reliability_uniform)
        base["reliability_quantile"] = _serialize_reliability_curve(summary.reliability_quantile)
    return base


def _filter_probability_zone(
    df: pl.DataFrame,
    low: float,
    high: float,
    *,
    include_high: bool,
) -> pl.DataFrame:
    p_col = pl.col("p_mkt").cast(pl.Float64)
    upper_cond = (p_col <= high) if include_high else (p_col < high)
    return df.filter((p_col >= low) & upper_cond)


def _compute_specular_flb_check(
    df: pl.DataFrame,
    zones: dict[str, dict[str, Any]],
    *,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    """Check YES/NO symmetry via ``gap(longshot_yes) + gap(favorite_yes)``.

    Under pure symmetric FLB (``alpha = 0, beta > 1``), longshots are overpriced
    (``gap < 0``) and favorites are underpriced (``gap > 0``) so their sum is
    approximately zero while ``gap(favorite) - gap(longshot) > 0``.
    Under directional YES-overpricing (``alpha < 0``), ``gap(longshot) + gap(favorite) < 0``.
    """
    longshot = zones["longshot_yes"]
    favorite = zones["favorite_yes"]

    gap_longshot = longshot["signed_bias"]
    gap_favorite = favorite["signed_bias"]
    gap_sum = (
        float(gap_longshot + gap_favorite)
        if gap_longshot is not None and gap_favorite is not None
        else None
    )
    gap_diff = (
        float(gap_favorite - gap_longshot)
        if gap_longshot is not None and gap_favorite is not None
        else None
    )

    if longshot["power_status"] == "insufficient" or favorite["power_status"] == "insufficient":
        return {
            "gap_longshot": gap_longshot,
            "gap_favorite": gap_favorite,
            "gap_sum_longshot_plus_favorite": _safe_float(gap_sum, 6),
            "gap_diff_favorite_minus_longshot": _safe_float(gap_diff, 6),
            "gap_sum_ci95": None,
            "gap_diff_ci95": None,
            "longshot_power_status": longshot["power_status"],
            "favorite_power_status": favorite["power_status"],
            "symmetry_diagnosis": "insufficient_power",
            "note": SUPPRESSED_POWER_NOTE,
        }

    p_col = pl.col("p_mkt").cast(pl.Float64)
    extremes = df.filter(((p_col >= 0.01) & (p_col < 0.20)) | ((p_col >= 0.80) & (p_col <= 0.99)))
    cluster_ids = _resolve_df_clusters(extremes)
    y_arr, p_arr = validate_binary_forecasts(extremes["outcome_y"], extremes["p_mkt"])

    # Canonical cluster grouping matching pm_quant.evaluation.bootstrap.cluster_bootstrap_metric
    grouped: dict[str, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        grouped.setdefault(cid, []).append(idx)
    sorted_keys = sorted(grouped.keys())
    n_clusters = len(sorted_keys)

    cluster_y: list[NDArray[np.float64]] = []
    cluster_p: list[NDArray[np.float64]] = []
    for key in sorted_keys:
        idxs = np.asarray(grouped[key], dtype=np.intp)
        yg = y_arr[idxs]
        pg = p_arr[idxs]
        if idxs.size > 1:
            order = np.lexsort((yg, pg))
            yg = yg[order]
            pg = pg[order]
        cluster_y.append(np.ascontiguousarray(yg, dtype=np.float64))
        cluster_p.append(np.ascontiguousarray(pg, dtype=np.float64))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    sum_reps: list[float] = []
    diff_reps: list[float] = []
    for b in range(n_resamples):
        draw = draws[b]
        yb = np.concatenate([cluster_y[int(g)] for g in draw])
        pb = np.concatenate([cluster_p[int(g)] for g in draw])
        l_mask = pb < 0.20
        f_mask = pb >= 0.80
        if bool(np.any(l_mask)) and bool(np.any(f_mask)):
            gl = float(np.mean(yb[l_mask] - pb[l_mask]))
            gf = float(np.mean(yb[f_mask] - pb[f_mask]))
            sum_reps.append(gl + gf)
            diff_reps.append(gf - gl)

    if len(sum_reps) < 2 or gap_sum is None or gap_diff is None:
        return {
            "gap_longshot": gap_longshot,
            "gap_favorite": gap_favorite,
            "gap_sum_longshot_plus_favorite": _safe_float(gap_sum, 6),
            "gap_diff_favorite_minus_longshot": _safe_float(gap_diff, 6),
            "gap_sum_ci95": None,
            "gap_diff_ci95": None,
            "longshot_power_status": longshot["power_status"],
            "favorite_power_status": favorite["power_status"],
            "symmetry_diagnosis": "insufficient_valid_resamples",
            "note": "Suppressed: too few bootstrap resamples contained both extreme zones",
        }

    sum_arr = np.asarray(sum_reps, dtype=np.float64)
    diff_arr = np.asarray(diff_reps, dtype=np.float64)
    sum_low, sum_high = np.quantile(sum_arr, [0.025, 0.975])
    diff_low, diff_high = np.quantile(diff_arr, [0.025, 0.975])

    if float(sum_high) < 0.0:
        diagnosis = "asymmetric_yes_overpricing"
    elif float(sum_low) > 0.0:
        diagnosis = "asymmetric_no_overpricing"
    else:
        diagnosis = "consistent_with_yes_no_symmetry"

    return {
        "gap_longshot": gap_longshot,
        "gap_favorite": gap_favorite,
        "gap_sum_longshot_plus_favorite": _safe_float(gap_sum, 6),
        "gap_diff_favorite_minus_longshot": _safe_float(gap_diff, 6),
        "gap_sum_ci95": {
            "estimate": _safe_float(gap_sum, 6),
            "std_error": _safe_float(float(np.std(sum_arr, ddof=1)), 6),
            "ci_low": _safe_float(float(sum_low), 6),
            "ci_high": _safe_float(float(sum_high), 6),
            "confidence_level": 0.95,
            "n_obs": int(extremes.height),
            "n_clusters": n_clusters,
            "n_valid_resamples": len(sum_reps),
            "n_resamples": n_resamples,
            "seed": seed,
        },
        "gap_diff_ci95": {
            "estimate": _safe_float(gap_diff, 6),
            "std_error": _safe_float(float(np.std(diff_arr, ddof=1)), 6),
            "ci_low": _safe_float(float(diff_low), 6),
            "ci_high": _safe_float(float(diff_high), 6),
            "confidence_level": 0.95,
            "n_obs": int(extremes.height),
            "n_clusters": n_clusters,
            "n_valid_resamples": len(diff_reps),
            "n_resamples": n_resamples,
            "seed": seed,
        },
        "longshot_power_status": longshot["power_status"],
        "favorite_power_status": favorite["power_status"],
        "symmetry_diagnosis": diagnosis,
        "note": None,
    }


def _evaluate_by_category(
    df: pl.DataFrame,
    venue: Venue,
    *,
    seed: int,
    n_resamples: int,
) -> dict[str, dict[str, Any]]:
    observed_cats = sorted(str(v) for v in df["canonical_category"].unique().to_list())
    counts = {
        cat: int(df.filter(pl.col("canonical_category") == cat).height) for cat in observed_cats
    }
    ordered_cats = sorted(observed_cats, key=lambda c: (-counts[c], c))

    out: dict[str, dict[str, Any]] = {}
    for cat in ordered_cats:
        sub = df.filter(pl.col("canonical_category") == cat)
        out[cat] = evaluate_stratum(sub, seed=seed, n_resamples=n_resamples)

    if venue == "polymarket":
        small_cats = sorted(cat for cat, cnt in counts.items() if cnt <= POLYMARKET_SMALL_CAT_MAX_N)
        if small_cats:
            pooled = df.filter(pl.col("canonical_category").is_in(small_cats))
            pooled_eval = evaluate_stratum(pooled, seed=seed, n_resamples=n_resamples)
            pooled_eval["pooled_categories"] = small_cats
            pooled_eval["pooling_rule"] = f"canonical_category N <= {POLYMARKET_SMALL_CAT_MAX_N}"
            out[SMALL_CATEGORY_LABEL] = pooled_eval

    return out


def _evaluate_by_volume_tier(
    df: pl.DataFrame,
    venue: Venue,
    *,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tier in VOLUME_TIER_ORDER:
        sub = df.filter(pl.col("vol_tier") == tier)
        out[tier] = evaluate_stratum(sub, seed=seed, n_resamples=n_resamples)

    if venue == "polymarket":
        trunc_mask = pl.col("trades_truncated").cast(pl.Boolean).fill_null(False)
        n_truncated = int(df.filter(trunc_mask).height)
        non_trunc = df.filter(~trunc_mask)

        excluded_by_tier = {
            tier: int(df.filter((pl.col("vol_tier") == tier) & trunc_mask).height)
            for tier in VOLUME_TIER_ORDER
        }
        original_tier_sens = {
            tier: evaluate_stratum(
                non_trunc.filter(pl.col("vol_tier") == tier),
                seed=seed,
                n_resamples=n_resamples,
            )
            for tier in VOLUME_TIER_ORDER
        }
        recomputed_tier_sens: dict[str, dict[str, Any]] = {}
        if non_trunc.height > 0:
            re_tiered = assign_venue_volume_tertiles(non_trunc.drop("vol_tier"))
            for tier in VOLUME_TIER_ORDER:
                recomputed_tier_sens[tier] = evaluate_stratum(
                    re_tiered.filter(pl.col("vol_tier") == tier),
                    seed=seed,
                    n_resamples=n_resamples,
                )

        out["sensitivity_excluding_truncated"] = {
            "n_excluded": n_truncated,
            "excluded_pct": _safe_float(100.0 * n_truncated / max(1, df.height), 4),
            "excluded_by_original_tier": excluded_by_tier,
            "overall": evaluate_stratum(non_trunc, seed=seed, n_resamples=n_resamples),
            "by_original_tier": original_tier_sens,
            "by_recomputed_tertile": recomputed_tier_sens,
        }
    else:
        trunc_mask = pl.col("trades_truncated").cast(pl.Boolean).fill_null(False)
        n_truncated = int(df.filter(trunc_mask).height)
        out["sensitivity_excluding_truncated"] = {
            "n_excluded": n_truncated,
            "excluded_pct": _safe_float(100.0 * n_truncated / max(1, df.height), 4),
            "note": "No truncated trade histories on Kalshi" if n_truncated == 0 else None,
        }

    return out


def _evaluate_by_contract_type(
    df: pl.DataFrame,
    venue: Venue,
    *,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    yes_no_audit: dict[str, dict[str, Any]] = {}
    for flag in ("yes_no", "symmetric_non_yes_no"):
        sub = df.filter(pl.col("yes_no_flag") == flag)
        yes_no_audit[flag] = evaluate_stratum(sub, seed=seed, n_resamples=n_resamples)

    subclasses: tuple[str, ...]
    if venue == "polymarket":
        subclasses = ("neg_risk_bracket", "standalone_binary")
    else:
        subclasses = ("sports_head_to_head", "threshold_or_bracket")

    structural: dict[str, dict[str, Any]] = {}
    for subclass in subclasses:
        sub = df.filter(pl.col("contract_subclass") == subclass)
        structural[subclass] = evaluate_stratum(sub, seed=seed, n_resamples=n_resamples)

    result: dict[str, Any] = {
        "is_yes_no_audit": yes_no_audit,
        "structural_subclass": structural,
    }
    if venue == "polymarket" and "neg_risk" in df.columns:
        result["neg_risk_audit_counts"] = {
            "true": int(df.filter(pl.col("neg_risk") == True).height),  # noqa: E712
            "false": int(df.filter(pl.col("neg_risk") == False).height),  # noqa: E712
            "null": int(df["neg_risk"].null_count()),
        }
    return result


def _evaluate_by_tau_bucket(
    df: pl.DataFrame,
    venue: Venue,
    *,
    seed: int,
    n_resamples: int,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for bucket in TAU_BUCKET_ORDER:
        sub = df.filter(pl.col("tau_bucket") == bucket)
        out[bucket] = evaluate_stratum(sub, seed=seed, n_resamples=n_resamples)

    if venue == "kalshi":
        sub_ge7 = df.filter(pl.col("tau_bucket_collapsed") == ">=7d")
        out[">=7d"] = evaluate_stratum(sub_ge7, seed=seed, n_resamples=n_resamples)

    return out


def _evaluate_tail_driver_check(
    df: pl.DataFrame,
    venue: Venue,
    *,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    """Decompose ``[0.60, 0.90)`` miscalibration across macro-categories for one venue."""
    p_col = pl.col("p_mkt").cast(pl.Float64)
    tail_df = df.filter((p_col >= TAIL_INTERVAL_LOW) & (p_col < TAIL_INTERVAL_HIGH))
    overall = evaluate_stratum(
        tail_df,
        seed=seed,
        n_resamples=n_resamples,
        include_glm=False,
    )

    macro_frames: dict[str, pl.DataFrame] = {}
    if venue == "kalshi":
        core_cats = ("sports", "economics", "weather")
        for cat in core_cats:
            macro_frames[cat] = tail_df.filter(pl.col("canonical_category") == cat)
        residual = tail_df.filter(~pl.col("canonical_category").is_in(list(core_cats)))
        if residual.height > 0:
            macro_frames["other_or_finance"] = residual
    else:
        macro_frames["politics"] = tail_df.filter(pl.col("canonical_category") == "politics")
        macro_frames["non_politics"] = tail_df.filter(pl.col("canonical_category") != "politics")

    n_tail = tail_df.height
    overall_bias = overall["signed_bias"]

    by_macro: dict[str, dict[str, Any]] = {}
    for name, sub in macro_frames.items():
        stats = evaluate_stratum(
            sub,
            seed=seed,
            n_resamples=n_resamples,
            include_glm=False,
        )
        weight = float(sub.height) / float(n_tail) if n_tail > 0 else 0.0
        sub_bias = stats["signed_bias"]
        contribution = weight * float(sub_bias) if sub_bias is not None else 0.0
        if overall_bias is not None and abs(float(overall_bias)) > 1e-12:
            share: float | None = contribution / float(overall_bias)
        else:
            share = None

        stats["tail_weight"] = _safe_float(weight, 6)
        stats["signed_bias_contribution"] = _safe_float(contribution, 6)
        stats["signed_bias_share"] = _safe_float(share, 6)
        by_macro[name] = stats

    primary_driver: str | None = None
    non_empty = [(name, item) for name, item in by_macro.items() if item["N"] > 0]
    if non_empty:
        if overall_bias is not None and abs(float(overall_bias)) > 1e-12:
            primary_driver = max(
                non_empty,
                key=lambda pair: (
                    pair[1]["signed_bias_share"]
                    if pair[1]["signed_bias_share"] is not None
                    else float("-inf")
                ),
            )[0]
        else:
            primary_driver = max(
                non_empty,
                key=lambda pair: abs(float(pair[1]["signed_bias_contribution"] or 0.0)),
            )[0]

    primary_summary = None
    if primary_driver is not None:
        drv = by_macro[primary_driver]
        primary_summary = {
            "macro_category": primary_driver,
            "N": drv["N"],
            "G": drv["G"],
            "cluster_ratio": drv["cluster_ratio"],
            "power_status": drv["power_status"],
            "signed_bias": drv["signed_bias"],
            "tail_weight": drv["tail_weight"],
            "signed_bias_contribution": drv["signed_bias_contribution"],
            "signed_bias_share": drv["signed_bias_share"],
        }

    return {
        "interval": TAIL_INTERVAL_LABEL,
        "overall": overall,
        "by_macro_category": by_macro,
        "primary_driver": primary_driver,
        "primary_driver_summary": primary_summary,
    }


def analyze_single_venue(
    venue: Venue,
    data_dir: Path,
    *,
    download_hf: bool = False,
    seed: int = 42,
    n_resamples: int = 2000,
    downloader: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Run stratified FLB and YES/NO symmetry diagnostics for one venue."""
    raw_df = load_venue_eda_frame(
        venue,
        data_dir,
        download_hf=download_hf,
        downloader=downloader,
    )
    df = enrich_venue_eda_frame(raw_df)

    venue_overall = evaluate_stratum(
        df,
        seed=seed,
        n_resamples=n_resamples,
        include_glm=True,
        include_reliability_curves=True,
    )

    probability_zones: dict[str, dict[str, Any]] = {}
    for zone_name, low, high, inc_high, label in PROBABILITY_ZONES:
        zone_df = _filter_probability_zone(df, low, high, include_high=inc_high)
        zone_eval = evaluate_stratum(
            zone_df,
            seed=seed,
            n_resamples=n_resamples,
            include_glm=False,
        )
        zone_eval["interval"] = label
        probability_zones[zone_name] = zone_eval

    specular_flb_check = _compute_specular_flb_check(
        df,
        probability_zones,
        seed=seed,
        n_resamples=n_resamples,
    )

    by_category = _evaluate_by_category(df, venue, seed=seed, n_resamples=n_resamples)
    by_volume_tier = _evaluate_by_volume_tier(df, venue, seed=seed, n_resamples=n_resamples)
    by_contract_type = _evaluate_by_contract_type(df, venue, seed=seed, n_resamples=n_resamples)
    by_tau_bucket = _evaluate_by_tau_bucket(df, venue, seed=seed, n_resamples=n_resamples)
    tail_driver_check = _evaluate_tail_driver_check(df, venue, seed=seed, n_resamples=n_resamples)

    return {
        "venue": venue,
        "venue_overall": venue_overall,
        "probability_zones": probability_zones,
        "specular_flb_check": specular_flb_check,
        "by_category": by_category,
        "by_volume_tier": by_volume_tier,
        "by_contract_type": by_contract_type,
        "by_tau_bucket": by_tau_bucket,
        "tail_driver_check": tail_driver_check,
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
    ov = report["venue_overall"]
    glm = ov["logit_flb"]
    spec = report["specular_flb_check"]
    tail = report["tail_driver_check"]

    bias_ci = ov["signed_bias_ci95"]
    bias_ci_str = (
        f"[{bias_ci['ci_low']:+.4f}, {bias_ci['ci_high']:+.4f}]"
        if bias_ci is not None
        else "suppressed"
    )
    print(
        f"[{venue}] N={ov['N']} G={ov['G']} (N/G={ov['cluster_ratio']:.2f}, "
        f"power={ov['power_status']}) | bias={ov['signed_bias']:+.4f} {bias_ci_str} | "
        f"Brier={ov['brier']['estimate']:.4f} BSS={ov['brier_skill_score']}"
    )
    if glm is not None and glm["alpha"] is not None:
        print(
            f"  GLM logit-FLB (in-sample exploratory): "
            f"alpha={glm['alpha']:+.4f} (SE={glm['alpha_se']:.4f}, p0={glm['p_alpha_eq_0']:.4g}), "
            f"beta={glm['beta']:.4f} (SE={glm['beta_se']:.4f}, "
            f"z1={glm['wald_z_beta_eq_1']:+.3f}, p1={glm['p_beta_eq_1']:.4g})"
        )
    else:
        reason = glm["note"] if glm else "G<20 or constant y"
        print(f"  GLM logit-FLB: suppressed/unavailable ({reason})")

    zone_parts = []
    for zname, _, _, _, _ in PROBABILITY_ZONES:
        z = report["probability_zones"][zname]
        gap = f"{z['signed_bias']:+.4f}" if z["signed_bias"] is not None else "N/A"
        zone_parts.append(f"{zname}(N={z['N']}/G={z['G']}): {gap}")
    print("  zones: " + " | ".join(zone_parts))
    print(
        f"  specular check: gap(longshot)+gap(favorite)="
        f"{spec['gap_sum_longshot_plus_favorite']} ({spec['symmetry_diagnosis']})"
    )

    tail_ov = tail["overall"]
    drv_parts = [
        f"{k}(N={v['N']}/G={v['G']}, bias={v['signed_bias']}, share={v['signed_bias_share']})"
        for k, v in tail["by_macro_category"].items()
    ]
    print(
        f"  tail [0.60,0.90): N={tail_ov['N']} G={tail_ov['G']} bias={tail_ov['signed_bias']} | "
        f"primary={tail['primary_driver']} | " + ", ".join(drv_parts)
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Week 5 Block 2 FLB stratified analysis script."""
    parser = argparse.ArgumentParser(
        description=(
            "Run separate Polymarket and Kalshi empirical favorite-longshot bias (FLB), "
            "YES/NO symmetry, and stratified calibration diagnostics."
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
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for cluster-bootstrap CIs (default: 42).",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=2000,
        help="Number of event-level cluster-bootstrap resamples (default: 2000).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON artifact path (default: reports/eda_artifacts/02_flb_stratified.json).",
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
        report = analyze_single_venue(
            venue,
            args.data_dir,
            download_hf=args.download_hf,
            seed=args.seed,
            n_resamples=args.n_resamples,
            downloader=downloader,
        )
        venues_payload[venue] = report
        _print_venue_summary(report)

    artifact = {
        "schema_version": "eda_flb_stratified_v1",
        "parameters": {
            "seed": args.seed,
            "n_resamples": args.n_resamples,
            "glm_min_clusters": GLM_MIN_CLUSTERS,
            "glm_clip_eps": GLM_CLIP_EPS,
            "exploratory_in_sample": True,
        },
        "venues": venues_payload,
    }
    out_path = _write_json_atomic(args.out, artifact)
    print(f"Wrote stratified FLB artifact to {out_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
