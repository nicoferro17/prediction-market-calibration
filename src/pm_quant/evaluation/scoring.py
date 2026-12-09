"""Strictly proper scoring rules for binary probabilistic forecasts.

Block 1 implements Brier Score, Brier Skill Score (BSS), and the exact Murphy
(1973) decomposition (reliability, resolution, uncertainty, and explicit
within-bin residual for continuous binned forecasts).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pm_quant.evaluation.types import (
    BinningStrategy,
    ForecastInput,
    MurphyDecomposition,
    _assign_bins,
    validate_binary_forecasts,
)


def brier_score_per_obs(
    y: ForecastInput,
    p: ForecastInput,
) -> NDArray[np.float64]:
    """Return the per-observation Brier Score ``(p_i - y_i)^2`` as a 1D ``float64`` array."""
    y_arr, p_arr = validate_binary_forecasts(y, p)
    diff = p_arr - y_arr
    return np.asarray(diff * diff, dtype=np.float64)


def brier_score(y: ForecastInput, p: ForecastInput) -> float:
    """Return the mean Brier Score in ``[0.0, 1.0]`` for binary outcomes ``y``."""
    return float(np.mean(brier_score_per_obs(y, p)))


def brier_skill_score(
    y: ForecastInput,
    p: ForecastInput,
    p_ref: ForecastInput | None = None,
) -> float:
    """Return the Brier Skill Score ``1 - BS(y, p) / BS_ref``.

    When ``p_ref is None``, uses the climatology baseline ``BS_ref = UNC = y_bar * (1 - y_bar)``.
    Raises ``ValueError`` if ``BS_ref == 0`` (e.g., all outcomes identical with no distinct
    reference forecast, or a perfect reference forecast).
    """
    y_arr, p_arr = validate_binary_forecasts(y, p)
    bs_model = float(np.mean((p_arr - y_arr) ** 2))

    if p_ref is None:
        base_rate = float(np.mean(y_arr))
        bs_ref = base_rate * (1.0 - base_rate)
    else:
        _, p_ref_arr = validate_binary_forecasts(y_arr, p_ref)
        bs_ref = float(np.mean((p_ref_arr - y_arr) ** 2))

    if bs_ref == 0.0:
        raise ValueError(
            "Reference Brier score is zero (climatology uncertainty is 0 or p_ref is perfect); "
            "Brier Skill Score is undefined"
        )
    return float(1.0 - bs_model / bs_ref)


def murphy_decomposition(
    y: ForecastInput,
    p: ForecastInput,
    *,
    n_bins: int = 10,
    strategy: BinningStrategy = "uniform",
) -> MurphyDecomposition:
    """Compute the Murphy (1973) decomposition of the Brier Score with explicit WBR.

    For ``strategy='exact'``, each distinct forecast probability forms its own bin
    and ``within_bin_residual == 0.0`` identically. For binned strategies
    (``'uniform'`` or ``'quantile'``), ``within_bin_residual`` captures the exact
    intra-bin forecast dispersion term:

        WBR = (1 / N) * sum_k sum_{i in B_k} [
            (p_i - p_bar_k)^2 - 2 * (p_i - p_bar_k) * (y_i - o_bar_k)
        ]

    so that ``brier_score == reliability - resolution + uncertainty + within_bin_residual``
    holds to machine precision on every dataset.
    """
    y_arr, p_arr = validate_binary_forecasts(y, p)
    n_obs = int(y_arr.shape[0])
    n_obs_f = float(n_obs)

    bs = float(np.mean((p_arr - y_arr) ** 2))
    base_rate = float(np.mean(y_arr))
    uncertainty = float(base_rate * (1.0 - base_rate))

    assignment = _assign_bins(p_arr, n_bins=n_bins, strategy=strategy)
    n_non_empty = assignment.n_non_empty_bins
    bin_ids = assignment.bin_ids

    counts = np.bincount(bin_ids, minlength=n_non_empty).astype(np.float64)
    p_sums = np.bincount(bin_ids, weights=p_arr, minlength=n_non_empty)
    y_sums = np.bincount(bin_ids, weights=y_arr, minlength=n_non_empty)

    p_bar_k = p_sums / counts
    o_bar_k = y_sums / counts
    weights = counts / n_obs_f

    reliability = float(np.sum(weights * (p_bar_k - o_bar_k) ** 2))
    resolution = float(np.sum(weights * (o_bar_k - base_rate) ** 2))
    brier_binned = float(reliability - resolution + uncertainty)

    if strategy == "exact":
        within_bin_residual = 0.0
    else:
        dp = p_arr - p_bar_k[bin_ids]
        dy = y_arr - o_bar_k[bin_ids]
        within_bin_residual = float(np.mean(dp * dp - 2.0 * dp * dy))

    return MurphyDecomposition(
        brier_score=bs,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        within_bin_residual=within_bin_residual,
        brier_binned=brier_binned,
        base_rate=base_rate,
        n_obs=n_obs,
        n_non_empty_bins=n_non_empty,
        strategy=strategy,
    )
