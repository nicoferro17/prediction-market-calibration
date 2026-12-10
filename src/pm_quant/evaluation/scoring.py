"""Strictly proper scoring rules and the KL-divergence <-> Kelly bridge.

Implements:
- Brier Score, Brier Skill Score (BSS), and exact Murphy (1973) decomposition
  with explicit within-bin residual (WBR).
- Natural-logarithm (nats) Log-Loss with symmetric ``eps`` clipping for
  numerical stability as ``p -> 0`` or ``p -> 1``.
- Binary Shannon entropy ``H(p)``, Bernoulli KL-divergence ``D_KL(p* || p_mkt)``,
  and the explicit frictionless Kelly log-wealth growth rate verifying
  ``Delta_G_Kelly(p*, p_mkt) == D_KL(p* || p_mkt)``.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from pm_quant.evaluation.types import (
    BinningStrategy,
    ForecastInput,
    KLKellyBridgeResult,
    MurphyDecomposition,
    _assign_bins,
    validate_binary_forecasts,
    validate_probabilities,
)

DEFAULT_LOG_LOSS_EPS: Final[float] = 1e-15


_FLOAT64_EPS: Final[float] = float(np.finfo(np.float64).eps)


def _validate_eps(eps: float) -> float:
    """Validate Log-Loss/KL clipping epsilon strictly inside ``[finfo(float64).eps, 0.5)``."""
    if isinstance(eps, bool) or not isinstance(eps, int | float):
        raise ValueError(f"eps must be a finite float in (0.0, 0.5), got {eps!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0 or eps_f >= 0.5:
        raise ValueError(f"eps must satisfy 0.0 < eps < 0.5, got {eps!r}")
    if eps_f < _FLOAT64_EPS:
        raise ValueError(
            f"eps must be >= float64 machine epsilon ({_FLOAT64_EPS!r}) so 1.0 - eps < 1.0, "
            f"got {eps!r}"
        )
    return eps_f


def _validate_probability_pair(
    p_true: ForecastInput,
    p_mkt: ForecastInput,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate two equal-length 1D probability vectors in ``[0.0, 1.0]``."""
    p_true_arr = validate_probabilities(p_true, name="p_true")
    p_mkt_arr = validate_probabilities(p_mkt, name="p_mkt")
    if p_true_arr.shape[0] != p_mkt_arr.shape[0]:
        raise ValueError(
            f"p_true and p_mkt must have the same length, got len(p_true)={p_true_arr.shape[0]} "
            f"and len(p_mkt)={p_mkt_arr.shape[0]}"
        )
    return p_true_arr, p_mkt_arr


# ---------------------------------------------------------------------------
# Brier Score, Brier Skill Score, and exact Murphy decomposition
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Log-Loss (nats), Shannon Entropy, KL-Divergence, and Kelly Growth Bridge
# ---------------------------------------------------------------------------


def log_loss_per_obs(
    y: ForecastInput,
    p: ForecastInput,
    *,
    eps: float = DEFAULT_LOG_LOSS_EPS,
) -> NDArray[np.float64]:
    """Return per-observation natural-log (nats) Log-Loss with symmetric ``eps`` clipping.

    Clips the probability assigned to the realized outcome symmetrically into
    ``[eps, 1.0 - eps]`` so ``LogLoss(1, 0) == LogLoss(0, 1) == -ln(eps)`` without
    IEEE-754 cancellation asymmetry or ``RuntimeWarning``.
    """
    eps_f = _validate_eps(eps)
    y_arr, p_arr = validate_binary_forecasts(y, p)

    p_yes = np.clip(p_arr, eps_f, 1.0 - eps_f)
    p_no = np.clip(1.0 - p_arr, eps_f, 1.0 - eps_f)
    realized_prob = np.where(y_arr == 1.0, p_yes, p_no)
    return np.asarray(-np.log(realized_prob), dtype=np.float64)


def log_loss(
    y: ForecastInput,
    p: ForecastInput,
    *,
    eps: float = DEFAULT_LOG_LOSS_EPS,
) -> float:
    """Return the mean binary Log-Loss in nats, bounded in ``[0, -ln(eps)]``."""
    return float(np.mean(log_loss_per_obs(y, p, eps=eps)))


def binary_entropy(p: ForecastInput) -> NDArray[np.float64]:
    """Return binary Shannon entropy ``H(p) = -p ln(p) - (1-p) ln(1-p)`` in nats.

    Uses the exact boundary convention ``0 * ln(0) = 0`` with zero warnings,
    returning values in ``[0.0, ln(2)]``.
    """
    p_arr = validate_probabilities(p, name="p")
    out = np.zeros_like(p_arr, dtype=np.float64)
    interior = (p_arr > 0.0) & (p_arr < 1.0)
    if bool(np.any(interior)):
        p_in = p_arr[interior]
        out[interior] = -(p_in * np.log(p_in) + (1.0 - p_in) * np.log1p(-p_in))
    return out


def _clip_bernoulli_probs(
    p_mkt: NDArray[np.float64],
    eps: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return symmetric ``(p_yes, p_no)`` market probabilities with optional ``eps`` clipping.

    Clipping ``p_mkt`` and ``1 - p_mkt`` symmetrically into ``[eps, 1 - eps]`` avoids
    IEEE-754 cancellation asymmetry at ``p_mkt in {0, 1}`` (matching :func:`log_loss_per_obs`).
    """
    if eps is None:
        return p_mkt, np.asarray(1.0 - p_mkt, dtype=np.float64)
    eps_f = _validate_eps(eps)
    p_yes = np.asarray(np.clip(p_mkt, eps_f, 1.0 - eps_f), dtype=np.float64)
    p_no = np.asarray(np.clip(1.0 - p_mkt, eps_f, 1.0 - eps_f), dtype=np.float64)
    return p_yes, p_no


def _bernoulli_cross_entropy_arr(
    p_true: NDArray[np.float64],
    p_yes: NDArray[np.float64],
    p_no: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute ``H(p_true, p_mkt) = -p_true ln(p_yes) - (1-p_true) ln(p_no)`` safely."""
    out = np.zeros_like(p_true, dtype=np.float64)

    t1_inf = (p_true > 0.0) & (p_yes == 0.0)
    t1_ok = (p_true > 0.0) & (p_yes > 0.0)
    if bool(np.any(t1_ok)):
        out[t1_ok] -= p_true[t1_ok] * np.log(p_yes[t1_ok])
    if bool(np.any(t1_inf)):
        out[t1_inf] = np.inf

    t2_inf = (p_true < 1.0) & (p_no == 0.0)
    t2_ok = (p_true < 1.0) & (p_no > 0.0)
    if bool(np.any(t2_ok)):
        out[t2_ok] -= (1.0 - p_true[t2_ok]) * np.log(p_no[t2_ok])
    if bool(np.any(t2_inf)):
        out[t2_inf] = np.inf

    return out


def _kl_divergence_bernoulli_arr(
    p_true: NDArray[np.float64],
    p_yes: NDArray[np.float64],
    p_no: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute Bernoulli KL-divergence ``D_KL(p_true || (p_yes, p_no))`` safely in nats."""
    term1 = np.zeros_like(p_true, dtype=np.float64)
    t1_inf = (p_true > 0.0) & (p_yes == 0.0)
    t1_ok = (p_true > 0.0) & (p_yes > 0.0)
    if bool(np.any(t1_ok)):
        term1[t1_ok] = p_true[t1_ok] * np.log(p_true[t1_ok] / p_yes[t1_ok])
    if bool(np.any(t1_inf)):
        term1[t1_inf] = np.inf

    term2 = np.zeros_like(p_true, dtype=np.float64)
    t2_inf = (p_true < 1.0) & (p_no == 0.0)
    t2_ok = (p_true < 1.0) & (p_no > 0.0)
    if bool(np.any(t2_ok)):
        q_true = 1.0 - p_true[t2_ok]
        term2[t2_ok] = q_true * np.log(q_true / p_no[t2_ok])
    if bool(np.any(t2_inf)):
        term2[t2_inf] = np.inf

    kl = term1 + term2
    return np.asarray(np.maximum(0.0, kl), dtype=np.float64)


def kl_divergence_bernoulli(
    p_true: ForecastInput,
    p_mkt: ForecastInput,
    *,
    eps: float | None = None,
) -> NDArray[np.float64]:
    """Return Bernoulli KL-divergence ``D_KL(p_true || p_mkt)`` in nats.

    When ``eps is None``, applies the exact limit convention ``0 * ln(0 / q) = 0``,
    returning ``0.0`` whenever ``p_true == p_mkt`` (including at ``0`` and ``1``)
    and ``+inf`` when ``p_mkt in {0, 1}`` with ``p_true != p_mkt``, without NaNs
    or IEEE-754 ``RuntimeWarning``. When ``eps is not None``, clips ``p_mkt`` and
    ``1 - p_mkt`` symmetrically into ``[eps, 1.0 - eps]`` to preserve YES/NO symmetry.
    """
    p_true_arr, p_mkt_arr = _validate_probability_pair(p_true, p_mkt)
    p_yes, p_no = _clip_bernoulli_probs(p_mkt_arr, eps)
    return _kl_divergence_bernoulli_arr(p_true_arr, p_yes, p_no)


def _frictionless_kelly_growth_arr(
    p_true: NDArray[np.float64],
    p_yes: NDArray[np.float64],
    p_no: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute frictionless Kelly log-wealth growth rate given symmetric ``(p_yes, p_no)``."""
    out = np.zeros_like(p_true, dtype=np.float64)

    # YES side: p_true > p_yes
    yes_edge = p_true > p_yes
    yes_inf = yes_edge & (p_yes == 0.0)
    if bool(np.any(yes_inf)):
        out[yes_inf] = np.inf

    yes_ok = yes_edge & (p_yes > 0.0)
    if bool(np.any(yes_ok)):
        pt = p_true[yes_ok]
        py = p_yes[yes_ok]
        f_star = (pt - py) / (1.0 - py)
        win_mult = 1.0 - f_star + f_star / py
        growth = pt * np.log(win_mult)
        lose_mask = pt < 1.0
        if bool(np.any(lose_mask)):
            growth[lose_mask] += (1.0 - pt[lose_mask]) * np.log1p(-f_star[lose_mask])
        out[yes_ok] = growth

    # NO side: (1 - p_true) > p_no (mutually exclusive with YES edge)
    no_edge = (~yes_edge) & ((1.0 - p_true) > p_no)
    no_inf = no_edge & (p_no == 0.0)
    if bool(np.any(no_inf)):
        out[no_inf] = np.inf

    no_ok = no_edge & (p_no > 0.0)
    if bool(np.any(no_ok)):
        pt = p_true[no_ok]
        pn = p_no[no_ok]
        p_win = 1.0 - pt
        f_star = (p_win - pn) / (1.0 - pn)
        win_mult = 1.0 - f_star + f_star / pn
        growth = p_win * np.log(win_mult)
        lose_mask = p_win < 1.0
        if bool(np.any(lose_mask)):
            growth[lose_mask] += (1.0 - p_win[lose_mask]) * np.log1p(-f_star[lose_mask])
        out[no_ok] = growth

    return np.asarray(np.maximum(0.0, out), dtype=np.float64)


def frictionless_kelly_growth_rate(
    p_true: ForecastInput,
    p_mkt: ForecastInput,
) -> NDArray[np.float64]:
    """Return optimal frictionless Kelly expected log-wealth growth rate ``Delta_G`` (nats).

    Explicitly computes the optimal Kelly bankroll fraction on the favorable side:
    - YES side (``p_true > p_mkt``): ``f* = (p_true - p_mkt) / (1 - p_mkt)``,
      ``p_win = p_true``, ``price_side = p_mkt``.
    - NO side (``p_true < p_mkt``): ``f* = (p_mkt - p_true) / p_mkt``,
      ``p_win = 1 - p_true``, ``price_side = 1 - p_mkt``.

    Evaluates ``Delta_G = p_win * ln(1 - f* + f* / price_side) + (1 - p_win) * ln(1 - f*)``,
    which is algebraically identical to ``D_KL(p_true || p_mkt)``.
    """
    p_true_arr, p_mkt_arr = _validate_probability_pair(p_true, p_mkt)
    p_yes, p_no = _clip_bernoulli_probs(p_mkt_arr, eps=None)
    return _frictionless_kelly_growth_arr(p_true_arr, p_yes, p_no)


def kl_kelly_bridge(
    p_true: ForecastInput,
    p_mkt: ForecastInput,
    *,
    eps: float | None = None,
) -> KLKellyBridgeResult:
    """Evaluate the cross-entropy, entropy, KL-divergence, and frictionless Kelly bridge.

    When ``eps is not None``, clips ``p_mkt`` and ``1 - p_mkt`` symmetrically into
    ``[eps, 1.0 - eps]`` consistently across cross-entropy, KL-divergence, and
    Kelly growth rate.
    """
    p_true_arr, p_mkt_arr = _validate_probability_pair(p_true, p_mkt)
    p_yes, p_no = _clip_bernoulli_probs(p_mkt_arr, eps)

    entropy = binary_entropy(p_true_arr)
    cross_entropy = _bernoulli_cross_entropy_arr(p_true_arr, p_yes, p_no)
    kl_vals = _kl_divergence_bernoulli_arr(p_true_arr, p_yes, p_no)
    kelly_vals = _frictionless_kelly_growth_arr(p_true_arr, p_yes, p_no)

    gaps = np.zeros_like(kl_vals, dtype=np.float64)
    not_both_inf = ~(np.isinf(kl_vals) & np.isinf(kelly_vals))
    if bool(np.any(not_both_inf)):
        gaps[not_both_inf] = np.abs(kelly_vals[not_both_inf] - kl_vals[not_both_inf])

    return KLKellyBridgeResult(
        mean_cross_entropy=float(np.mean(cross_entropy)),
        mean_entropy=float(np.mean(entropy)),
        mean_kl_divergence=float(np.mean(kl_vals)),
        mean_kelly_growth_rate=float(np.mean(kelly_vals)),
        max_abs_bridge_gap=float(np.max(gaps)),
    )
