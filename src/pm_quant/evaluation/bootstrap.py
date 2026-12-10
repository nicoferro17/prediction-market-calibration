"""Event-level cluster-bootstrap inference and unified calibration evaluation facade.

Prediction markets frequently group mutually dependent binary contracts under a
shared ``event_id`` (e.g., CPI/weather threshold brackets on Kalshi or
``negRisk`` groups on Polymarket). Resampling rows i.i.d. understates standard
errors by up to ``sqrt(m)`` for cluster size ``m``; this module resamples whole
clusters with replacement using a deterministic ``np.random.default_rng(seed)``
and guards against collapsing ``event_id=None`` observations into one synthetic
cluster.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from pm_quant.evaluation.calibration import (
    expected_calibration_error,
    reliability_curve,
    spiegelhalter_z_test,
)
from pm_quant.evaluation.scoring import (
    DEFAULT_LOG_LOSS_EPS,
    brier_score,
    log_loss,
    murphy_decomposition,
)
from pm_quant.evaluation.types import (
    BootstrapCI,
    CalibrationSummary,
    ClusterIdInput,
    ForecastInput,
    MetricFn,
    validate_binary_forecasts,
)


def _to_optional_str_list(values: ClusterIdInput, name: str) -> list[str | None]:
    """Coerce a 1D Sequence, ndarray, or Polars Series into a list of ``str | None``."""
    if isinstance(values, str | bytes | bytearray):
        raise ValueError(f"{name} must be a 1D sequence of IDs, not {type(values).__name__}")

    raw_items: list[Any]
    if isinstance(values, pl.Series):
        raw_items = values.to_list()
    elif isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-dimensional, got {values.ndim}D array")
        raw_items = values.tolist()
    elif isinstance(values, Sequence):
        raw_items = list(values)
    else:
        raise ValueError(
            f"{name} must be a 1D Sequence, numpy ndarray, or Polars Series, "
            f"got {type(values).__name__}"
        )

    out: list[str | None] = []
    for item in raw_items:
        if item is None:
            out.append(None)
        elif isinstance(item, float | np.floating) and math.isnan(float(item)):
            out.append(None)
        elif isinstance(item, str):
            stripped = item.strip()
            out.append(stripped if stripped else None)
        else:
            stripped = str(item).strip()
            out.append(stripped if stripped else None)
    return out


def resolve_cluster_ids(
    event_ids: ClusterIdInput,
    *,
    market_ids: ClusterIdInput | None = None,
    venues: ClusterIdInput | None = None,
) -> tuple[str, ...]:
    """Normalize event IDs into non-empty cluster keys without collapsing ``None`` entries.

    Each non-empty ``event_id`` is whitespace-stripped and preserved (or scoped as
    ``f"{venue}:{event_id}"`` when ``venues`` is provided so matching IDs across
    different venues never merge on combined datasets). Any row with ``event_id``
    equal to ``None`` or blank is assigned a unique singleton key:
    ``f"singleton:{venue}:{market_id}"`` when ``market_ids`` is supplied (with
    ``venue`` defaulting to ``"unknown"`` if ``venues`` is omitted or missing),
    or ``f"singleton_row:{idx}"`` when ``market_ids`` is unavailable.
    """
    norm_events = _to_optional_str_list(event_ids, "event_ids")
    n_obs = len(norm_events)
    if n_obs == 0:
        raise ValueError("event_ids must be non-empty")

    norm_markets: list[str | None] | None = None
    if market_ids is not None:
        norm_markets = _to_optional_str_list(market_ids, "market_ids")
        if len(norm_markets) != n_obs:
            raise ValueError(
                f"market_ids length ({len(norm_markets)}) must match event_ids length ({n_obs})"
            )

    norm_venues: list[str | None] | None = None
    if venues is not None:
        norm_venues = _to_optional_str_list(venues, "venues")
        if len(norm_venues) != n_obs:
            raise ValueError(
                f"venues length ({len(norm_venues)}) must match event_ids length ({n_obs})"
            )

    resolved: list[str] = []
    for idx, ev in enumerate(norm_events):
        venue_key = norm_venues[idx] if norm_venues is not None else None
        venue_part = venue_key if venue_key is not None else "unknown"
        if ev is not None:
            resolved.append(f"{venue_part}:{ev}" if norm_venues is not None else ev)
            continue

        market_key = norm_markets[idx] if norm_markets is not None else None
        if market_key is not None:
            resolved.append(f"singleton:{venue_part}:{market_key}")
        else:
            resolved.append(f"singleton_row:{idx}")

    return tuple(resolved)


def _validate_bootstrap_params(
    *,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> float:
    """Validate bootstrap hyperparameters and return ``confidence_level`` as float."""
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 2:
        raise ValueError(f"n_resamples must be an integer >= 2, got {n_resamples!r}")
    if isinstance(confidence_level, bool) or not isinstance(confidence_level, int | float):
        raise ValueError(
            f"confidence_level must be a finite float in (0.0, 1.0), got {confidence_level!r}"
        )
    conf = float(confidence_level)
    if not math.isfinite(conf) or conf <= 0.0 or conf >= 1.0:
        raise ValueError(
            f"confidence_level must satisfy 0.0 < confidence_level < 1.0, got {conf!r}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    return conf


def _summarize_replicates(
    *,
    estimate: float,
    replicates: NDArray[np.float64],
    confidence_level: float,
    n_obs: int,
    n_clusters: int,
    n_resamples: int,
    seed: int,
) -> BootstrapCI:
    """Compute bootstrap mean, sample standard error (ddof=1), and percentile CI."""
    if not math.isfinite(estimate):
        raise ValueError(f"metric_fn returned non-finite point estimate: {estimate!r}")
    if not bool(np.all(np.isfinite(replicates))):
        raise ValueError("metric_fn returned non-finite value during bootstrap resampling")

    alpha = 1.0 - confidence_level
    ci_low, ci_high = np.quantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        estimate=float(estimate),
        bootstrap_mean=float(np.mean(replicates)),
        std_error=float(np.std(replicates, ddof=1)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence_level=confidence_level,
        n_obs=n_obs,
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        seed=seed,
    )


def cluster_bootstrap_metric(
    y: ForecastInput,
    p: ForecastInput,
    cluster_ids: ClusterIdInput,
    metric_fn: MetricFn,
    *,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Estimate a calibration metric and cluster-bootstrap CI grouped by ``cluster_ids``.

    Named clusters are ordered lexicographically with within-cluster observations
    ordered canonically by ``(p_i, y_i)``; any ``None`` or blank cluster IDs are
    promoted to unique singleton clusters ordered canonically by ``(p_i, y_i)``,
    guaranteeing complete invariance to input row permutations for any fixed ``seed``.
    """
    conf = _validate_bootstrap_params(
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    y_arr, p_arr = validate_binary_forecasts(y, p)
    norm_ids = _to_optional_str_list(cluster_ids, "cluster_ids")
    n_obs = int(y_arr.shape[0])
    if len(norm_ids) != n_obs:
        raise ValueError(f"cluster_ids length ({len(norm_ids)}) must match y/p length ({n_obs})")

    grouped: dict[str, list[int]] = {}
    anon_indices: list[int] = []
    for idx, cid in enumerate(norm_ids):
        if cid is None:
            anon_indices.append(idx)
        else:
            grouped.setdefault(cid, []).append(idx)

    sorted_cluster_keys = sorted(grouped.keys())
    n_clusters = len(sorted_cluster_keys) + len(anon_indices)
    if n_clusters < 2:
        raise ValueError(f"Cluster bootstrap requires at least 2 unique clusters, got {n_clusters}")

    cluster_y: list[NDArray[np.float64]] = []
    cluster_p: list[NDArray[np.float64]] = []
    for key in sorted_cluster_keys:
        idxs = np.asarray(grouped[key], dtype=np.intp)
        yg = y_arr[idxs]
        pg = p_arr[idxs]
        if idxs.size > 1:
            order = np.lexsort((yg, pg))
            yg = yg[order]
            pg = pg[order]
        cluster_y.append(np.ascontiguousarray(yg, dtype=np.float64))
        cluster_p.append(np.ascontiguousarray(pg, dtype=np.float64))

    if anon_indices:
        anon_indices.sort(key=lambda i: (float(p_arr[i]), float(y_arr[i])))
        for idx in anon_indices:
            cluster_y.append(np.array([y_arr[idx]], dtype=np.float64))
            cluster_p.append(np.array([p_arr[idx]], dtype=np.float64))

    y_canonical = np.concatenate(cluster_y)
    p_canonical = np.concatenate(cluster_p)
    estimate = float(metric_fn(y_canonical, p_canonical))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    replicates = np.empty(n_resamples, dtype=np.float64)

    all_singletons = n_clusters == n_obs
    if all_singletons:
        for b in range(n_resamples):
            draw = draws[b]
            replicates[b] = float(metric_fn(y_canonical[draw], p_canonical[draw]))
    else:
        for b in range(n_resamples):
            draw = draws[b]
            y_boot = np.concatenate([cluster_y[int(g)] for g in draw])
            p_boot = np.concatenate([cluster_p[int(g)] for g in draw])
            replicates[b] = float(metric_fn(y_boot, p_boot))

    return _summarize_replicates(
        estimate=estimate,
        replicates=replicates,
        confidence_level=conf,
        n_obs=n_obs,
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        seed=seed,
    )


def cluster_bootstrap_diff(
    y: ForecastInput,
    p_model: ForecastInput,
    p_ref: ForecastInput,
    cluster_ids: ClusterIdInput,
    metric_fn: MetricFn,
    *,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Paired cluster-bootstrap CI for ``metric_fn(y, p_model) - metric_fn(y, p_ref)``.

    Both forecasts share the exact same drawn cluster indices on every resample so
    common event-level variance cancels out cleanly.
    """
    conf = _validate_bootstrap_params(
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    y_arr, p_model_arr = validate_binary_forecasts(y, p_model)
    _, p_ref_arr = validate_binary_forecasts(y_arr, p_ref)
    norm_ids = _to_optional_str_list(cluster_ids, "cluster_ids")
    n_obs = int(y_arr.shape[0])
    if len(norm_ids) != n_obs:
        raise ValueError(f"cluster_ids length ({len(norm_ids)}) must match y/p length ({n_obs})")

    grouped: dict[str, list[int]] = {}
    anon_indices: list[int] = []
    for idx, cid in enumerate(norm_ids):
        if cid is None:
            anon_indices.append(idx)
        else:
            grouped.setdefault(cid, []).append(idx)

    sorted_cluster_keys = sorted(grouped.keys())
    n_clusters = len(sorted_cluster_keys) + len(anon_indices)
    if n_clusters < 2:
        raise ValueError(f"Cluster bootstrap requires at least 2 unique clusters, got {n_clusters}")

    cluster_y: list[NDArray[np.float64]] = []
    cluster_pm: list[NDArray[np.float64]] = []
    cluster_pr: list[NDArray[np.float64]] = []
    for key in sorted_cluster_keys:
        idxs = np.asarray(grouped[key], dtype=np.intp)
        yg = y_arr[idxs]
        pmg = p_model_arr[idxs]
        prg = p_ref_arr[idxs]
        if idxs.size > 1:
            order = np.lexsort((yg, prg, pmg))
            yg = yg[order]
            pmg = pmg[order]
            prg = prg[order]
        cluster_y.append(np.ascontiguousarray(yg, dtype=np.float64))
        cluster_pm.append(np.ascontiguousarray(pmg, dtype=np.float64))
        cluster_pr.append(np.ascontiguousarray(prg, dtype=np.float64))

    if anon_indices:
        anon_indices.sort(
            key=lambda i: (float(p_model_arr[i]), float(p_ref_arr[i]), float(y_arr[i]))
        )
        for idx in anon_indices:
            cluster_y.append(np.array([y_arr[idx]], dtype=np.float64))
            cluster_pm.append(np.array([p_model_arr[idx]], dtype=np.float64))
            cluster_pr.append(np.array([p_ref_arr[idx]], dtype=np.float64))

    y_canonical = np.concatenate(cluster_y)
    pm_canonical = np.concatenate(cluster_pm)
    pr_canonical = np.concatenate(cluster_pr)
    estimate = float(metric_fn(y_canonical, pm_canonical)) - float(
        metric_fn(y_canonical, pr_canonical)
    )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    replicates = np.empty(n_resamples, dtype=np.float64)

    all_singletons = n_clusters == n_obs
    if all_singletons:
        for b in range(n_resamples):
            draw = draws[b]
            yb = y_canonical[draw]
            replicates[b] = float(metric_fn(yb, pm_canonical[draw])) - float(
                metric_fn(yb, pr_canonical[draw])
            )
    else:
        for b in range(n_resamples):
            draw = draws[b]
            yb = np.concatenate([cluster_y[int(g)] for g in draw])
            pmb = np.concatenate([cluster_pm[int(g)] for g in draw])
            prb = np.concatenate([cluster_pr[int(g)] for g in draw])
            replicates[b] = float(metric_fn(yb, pmb)) - float(metric_fn(yb, prb))

    return _summarize_replicates(
        estimate=estimate,
        replicates=replicates,
        confidence_level=conf,
        n_obs=n_obs,
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        seed=seed,
    )


def evaluate_calibration(
    y: ForecastInput,
    p: ForecastInput,
    cluster_ids: ClusterIdInput,
    *,
    n_bins: int = 10,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    eps: float = DEFAULT_LOG_LOSS_EPS,
) -> CalibrationSummary:
    """Compute all Pillar 1 probabilistic calibration metrics with cluster-bootstrap CIs.

    Evaluates Brier Score, Log-Loss (nats), uniform & quantile ECE with
    event-level cluster-bootstrap confidence intervals, uniform & exact Murphy
    decompositions, uniform & quantile reliability curves, and the Spiegelhalter
    z-test in a single deterministic pass.
    """
    y_arr, p_arr = validate_binary_forecasts(y, p)
    norm_ids = _to_optional_str_list(cluster_ids, "cluster_ids")
    n_obs = int(y_arr.shape[0])
    if len(norm_ids) != n_obs:
        raise ValueError(f"cluster_ids length ({len(norm_ids)}) must match y/p length ({n_obs})")

    murphy_uniform = murphy_decomposition(y_arr, p_arr, n_bins=n_bins, strategy="uniform")
    murphy_exact = murphy_decomposition(y_arr, p_arr, strategy="exact")
    rel_uniform = reliability_curve(y_arr, p_arr, n_bins=n_bins, strategy="uniform")
    rel_quantile = reliability_curve(y_arr, p_arr, n_bins=n_bins, strategy="quantile")
    spiegelhalter = spiegelhalter_z_test(y_arr, p_arr)

    brier_ci = cluster_bootstrap_metric(
        y_arr,
        p_arr,
        norm_ids,
        brier_score,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    log_loss_ci = cluster_bootstrap_metric(
        y_arr,
        p_arr,
        norm_ids,
        lambda yb, pb: log_loss(yb, pb, eps=eps),
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    ece_uniform_ci = cluster_bootstrap_metric(
        y_arr,
        p_arr,
        norm_ids,
        lambda yb, pb: expected_calibration_error(yb, pb, n_bins=n_bins, strategy="uniform"),
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    ece_quantile_ci = cluster_bootstrap_metric(
        y_arr,
        p_arr,
        norm_ids,
        lambda yb, pb: expected_calibration_error(yb, pb, n_bins=n_bins, strategy="quantile"),
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )

    return CalibrationSummary(
        n_obs=n_obs,
        n_clusters=brier_ci.n_clusters,
        brier=brier_ci,
        log_loss=log_loss_ci,
        ece_uniform=ece_uniform_ci,
        ece_quantile=ece_quantile_ci,
        murphy_uniform=murphy_uniform,
        murphy_exact=murphy_exact,
        reliability_uniform=rel_uniform,
        reliability_quantile=rel_quantile,
        spiegelhalter=spiegelhalter,
    )
