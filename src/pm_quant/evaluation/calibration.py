"""Calibration diagnostics: reliability curves, ECE/MCE/RMSCE, and Spiegelhalter z-test.

Reuses the shared binning logic (:func:`pm_quant.evaluation.types._assign_bins`)
from :func:`pm_quant.evaluation.scoring.murphy_decomposition` so that binned
calibration diagnostics satisfy ``curve.rmsce ** 2 == murphy.reliability`` to
machine precision for both uniform and quantile binning.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from scipy import stats  # type: ignore[import-untyped]

from pm_quant.evaluation.types import (
    ForecastInput,
    ReliabilityBin,
    ReliabilityCurve,
    ReliabilityStrategy,
    SpiegelhalterResult,
    _assign_bins,
    validate_binary_forecasts,
)

_VALID_RELIABILITY_STRATEGIES: Final[frozenset[str]] = frozenset({"uniform", "quantile"})
_SPIEGELHALTER_VAR_EPS: Final[float] = 1e-30


def reliability_curve(
    y: ForecastInput,
    p: ForecastInput,
    *,
    n_bins: int = 10,
    strategy: ReliabilityStrategy = "uniform",
) -> ReliabilityCurve:
    """Compute a binned reliability curve along with ECE, MCE, and RMSCE.

    Empty bins are excluded from ``ReliabilityCurve.bins`` and never contribute
    ``NaN`` to the weighted summary errors; remaining non-empty bins are ordered
    by ascending probability interval with sequential ``bin_index`` ``0 .. K - 1``
    and weights summing exactly to ``1.0``.

    Bin assignment is shared with :func:`pm_quant.evaluation.scoring.murphy_decomposition`,
    ensuring ``curve.rmsce ** 2 == murphy_decomposition(y, p, n_bins=n_bins,
    strategy=strategy).reliability``.
    """
    if strategy not in _VALID_RELIABILITY_STRATEGIES:
        raise ValueError(
            f"strategy must be one of {sorted(_VALID_RELIABILITY_STRATEGIES)}, got {strategy!r}"
        )

    y_arr, p_arr = validate_binary_forecasts(y, p)
    n_obs = int(y_arr.shape[0])
    n_obs_f = float(n_obs)

    assignment = _assign_bins(p_arr, n_bins=n_bins, strategy=strategy)
    n_non_empty = assignment.n_non_empty_bins
    bin_ids = assignment.bin_ids

    counts_int = np.bincount(bin_ids, minlength=n_non_empty)
    counts_f = counts_int.astype(np.float64)
    p_sums = np.bincount(bin_ids, weights=p_arr, minlength=n_non_empty)
    y_sums = np.bincount(bin_ids, weights=y_arr, minlength=n_non_empty)

    mean_preds = p_sums / counts_f
    emp_freqs = y_sums / counts_f
    weights = counts_f / n_obs_f
    abs_gaps = np.abs(emp_freqs - mean_preds)
    bin_vars = np.maximum(0.0, emp_freqs * (1.0 - emp_freqs)) / counts_f
    std_errs = np.sqrt(bin_vars)

    bins: list[ReliabilityBin] = []
    for k in range(n_non_empty):
        bins.append(
            ReliabilityBin(
                bin_index=k,
                lower_edge=assignment.lower_edges[k],
                upper_edge=assignment.upper_edges[k],
                count=int(counts_int[k]),
                weight=float(weights[k]),
                mean_pred=float(mean_preds[k]),
                empirical_freq=float(emp_freqs[k]),
                abs_gap=float(abs_gaps[k]),
                std_err=float(std_errs[k]),
            )
        )

    ece = float(np.sum(weights * abs_gaps))
    mce = float(np.max(abs_gaps))
    rmsce = float(math.sqrt(float(np.sum(weights * (abs_gaps * abs_gaps)))))

    return ReliabilityCurve(
        strategy=strategy,
        n_bins_requested=n_bins,
        bins=tuple(bins),
        n_obs=n_obs,
        ece=ece,
        mce=mce,
        rmsce=rmsce,
    )


def expected_calibration_error(
    y: ForecastInput,
    p: ForecastInput,
    *,
    n_bins: int = 10,
    strategy: ReliabilityStrategy = "uniform",
) -> float:
    """Return the Expected Calibration Error (ECE) for ``uniform`` or ``quantile`` binning."""
    return reliability_curve(y, p, n_bins=n_bins, strategy=strategy).ece


def spiegelhalter_z_test(
    y: ForecastInput,
    p: ForecastInput,
) -> SpiegelhalterResult:
    """Compute the two-sided Spiegelhalter (1986) z-test for global calibration.

    Under the null hypothesis ``H_0: E[y_i | p_i] = p_i`` with **conditionally
    independent** binary outcomes ``y_i | p_i``, the Brier Score satisfies:

    - ``E_0[BS] = (1 / N) * sum(p_i * (1 - p_i))``
    - ``Var_0[BS] = (1 / N^2) * sum((1 - 2 * p_i)^2 * p_i * (1 - p_i))``
    - ``z = (BS - E_0[BS]) / sqrt(Var_0[BS]) ~ N(0, 1)`` asymptotically.

    Note:
        This test strictly assumes conditional independence of ``y_i | p_i`` across
        observations. In prediction markets with multi-bracket events sharing an
        ``event_id`` (e.g., CPI/weather thresholds or Polymarket ``negRisk`` groups),
        intra-event correlation can inflate ``|z|``; pair this diagnostic with
        event-level cluster-bootstrap confidence intervals
        (:func:`pm_quant.evaluation.bootstrap.cluster_bootstrap_metric`).

    When ``Var_0 <= 1e-30`` (e.g., all ``p_i == 0.5`` or all ``p_i in {0, 1}``),
    returns ``is_degenerate=True``, ``std_null=0.0``, ``z_stat=nan``, and
    ``p_value=nan`` without raising ``ZeroDivisionError``.
    """
    y_arr, p_arr = validate_binary_forecasts(y, p)
    n_obs = int(y_arr.shape[0])
    n_obs_f = float(n_obs)

    bs = float(np.mean((p_arr - y_arr) ** 2))
    pq = p_arr * (1.0 - p_arr)
    expected_null = float(np.mean(pq))
    variance_null = float(np.sum(((1.0 - 2.0 * p_arr) ** 2) * pq) / (n_obs_f * n_obs_f))

    if variance_null <= _SPIEGELHALTER_VAR_EPS:
        return SpiegelhalterResult(
            brier_score=bs,
            expected_brier_null=expected_null,
            variance_null=variance_null,
            std_null=0.0,
            z_stat=float("nan"),
            p_value=float("nan"),
            is_degenerate=True,
            n_obs=n_obs,
        )

    std_null = math.sqrt(variance_null)
    z_stat = (bs - expected_null) / std_null
    p_value = float(2.0 * stats.norm.sf(abs(z_stat)))

    return SpiegelhalterResult(
        brier_score=bs,
        expected_brier_null=expected_null,
        variance_null=variance_null,
        std_null=std_null,
        z_stat=float(z_stat),
        p_value=p_value,
        is_degenerate=False,
        n_obs=n_obs,
    )
