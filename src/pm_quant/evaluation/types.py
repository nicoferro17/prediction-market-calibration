"""Shared immutable dataclasses, input validators, and binning helpers for ``pm_quant.evaluation``.

All validators accept Python sequences, NumPy 1D arrays, and Polars Series
(including ``Decimal(12, 6)`` and ``UInt8`` columns from
``HISTORICAL_CALIBRATION_SCHEMA_V1``) and normalize them strictly to contiguous
1D ``float64`` NumPy arrays without mutating callers' inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

ForecastInput = Sequence[int | float | Decimal | np.number[Any]] | NDArray[Any] | pl.Series
ClusterIdInput = Sequence[str | None] | NDArray[Any] | pl.Series
MetricFn = Callable[[NDArray[np.float64], NDArray[np.float64]], float]
BinningStrategy = Literal["exact", "uniform", "quantile"]
ReliabilityStrategy = Literal["uniform", "quantile"]

_VALID_BINNING_STRATEGIES: frozenset[str] = frozenset({"exact", "uniform", "quantile"})


def _sequence_to_float64(values: Sequence[Any], name: str) -> NDArray[np.float64]:
    """Convert a Python sequence of numeric scalars (including ``Decimal``) to 1D ``float64``."""
    out: list[float] = []
    for idx, item in enumerate(values):
        if isinstance(item, bool | np.bool_):
            raise ValueError(
                f"{name} must contain numeric values, not boolean at index {idx}: {item!r}"
            )
        if item is None:
            raise ValueError(f"{name} must not contain null/None values (index {idx})")
        if isinstance(item, Decimal):
            out.append(float(item))
        elif isinstance(item, int | float | np.number):
            out.append(float(item))
        else:
            raise ValueError(
                f"{name} contains unsupported element type {type(item).__name__} at index {idx}"
            )
    return np.asarray(out, dtype=np.float64)


def _to_float64_1d(values: Any, name: str) -> NDArray[np.float64]:
    """Coerce a supported 1D numeric container into a finite, non-empty 1D ``float64`` array."""
    if isinstance(values, str | bytes | bytearray):
        raise ValueError(f"{name} must be a 1D numeric sequence, not {type(values).__name__}")

    arr: NDArray[np.float64]
    if isinstance(values, pl.Series):
        if values.dtype == pl.Boolean:
            raise ValueError(f"{name} must be numeric, not Polars Boolean Series")
        if values.dtype == pl.Null or values.null_count() > 0:
            raise ValueError(f"{name} must not contain null values")
        if values.dtype.is_numeric():
            arr = np.asarray(values.cast(pl.Float64).to_numpy(), dtype=np.float64)
        elif values.dtype == pl.Object:
            arr = _sequence_to_float64(values.to_list(), name)
        else:
            raise ValueError(f"{name} has unsupported Polars dtype {values.dtype!r}")
    elif isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-dimensional, got {values.ndim}D array")
        if values.dtype == np.bool_:
            raise ValueError(f"{name} must be numeric, not boolean ndarray")
        if values.dtype == object:
            arr = _sequence_to_float64(values.tolist(), name)
        elif np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer):
            arr = np.asarray(values, dtype=np.float64)
        else:
            raise ValueError(f"{name} has unsupported numpy dtype {values.dtype!r}")
    elif isinstance(values, Sequence):
        arr = _sequence_to_float64(values, name)
    else:
        raise ValueError(
            f"{name} must be a 1D Sequence, numpy ndarray, or Polars Series, "
            f"got {type(values).__name__}"
        )

    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got {arr.ndim}D")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")
    return arr


def validate_probabilities(p: ForecastInput, *, name: str = "p") -> NDArray[np.float64]:
    """Validate and coerce 1D probability forecasts into finite ``float64`` in ``[0, 1]``."""
    p_arr = _to_float64_1d(p, name)
    if bool(np.any((p_arr < 0.0) | (p_arr > 1.0))):
        min_val = float(np.min(p_arr))
        max_val = float(np.max(p_arr))
        raise ValueError(
            f"{name} probabilities must lie in [0.0, 1.0], got range [{min_val!r}, {max_val!r}]"
        )
    return p_arr


def validate_binary_forecasts(
    y: ForecastInput,
    p: ForecastInput,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate binary outcomes ``y`` in ``{0, 1}`` and probabilities ``p`` in ``[0, 1]``.

    Accepts Python sequences (including ``Decimal``), 1D NumPy arrays, and Polars
    Series (including ``Decimal(12, 6)`` and ``UInt8``). Rejects empty inputs,
    mismatched lengths, booleans, nulls, NaN/Inf, non-binary outcomes, and
    out-of-range probabilities.
    """
    y_arr = _to_float64_1d(y, "y")
    p_arr = validate_probabilities(p, name="p")

    if y_arr.shape[0] != p_arr.shape[0]:
        raise ValueError(
            f"y and p must have the same length, got len(y)={y_arr.shape[0]} "
            f"and len(p)={p_arr.shape[0]}"
        )

    invalid_y = (y_arr != 0.0) & (y_arr != 1.0)
    if bool(np.any(invalid_y)):
        sample_bad = float(y_arr[invalid_y][0])
        raise ValueError(f"y must contain strictly binary values in {{0, 1}}, got {sample_bad!r}")

    return y_arr, p_arr


@dataclass(frozen=True, slots=True)
class _BinAssignment:
    """Internal representation of non-empty probability bin assignments."""

    bin_ids: NDArray[np.intp]
    lower_edges: tuple[float, ...]
    upper_edges: tuple[float, ...]
    n_non_empty_bins: int


def _assign_bins(
    p: NDArray[np.float64],
    *,
    n_bins: int,
    strategy: BinningStrategy,
) -> _BinAssignment:
    """Assign validated 1D probabilities ``p`` to contiguous non-empty bin IDs ``0 .. K-1``.

    Shared by :func:`pm_quant.evaluation.scoring.murphy_decomposition` and
    :func:`pm_quant.evaluation.calibration.reliability_curve` to guarantee exact
    binning parity (e.g. ``RMSCE**2 == REL``).
    """
    if strategy not in _VALID_BINNING_STRATEGIES:
        raise ValueError(
            f"strategy must be one of {sorted(_VALID_BINNING_STRATEGIES)}, got {strategy!r}"
        )

    if strategy == "exact":
        unique_p, inverse = np.unique(p, return_inverse=True)
        edges_tuple = tuple(float(val) for val in unique_p)
        return _BinAssignment(
            bin_ids=np.asarray(inverse, dtype=np.intp),
            lower_edges=edges_tuple,
            upper_edges=edges_tuple,
            n_non_empty_bins=len(edges_tuple),
        )

    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")

    if strategy == "uniform":
        edges = np.arange(n_bins + 1, dtype=np.float64) / float(n_bins)
        # Right-open intervals [e_k, e_{k+1}) for k < B-1; closed [e_{B-1}, 1.0] for the last bin.
        raw_ids = np.searchsorted(edges[1:-1], p, side="right")
        raw_lowers = edges[:-1]
        raw_uppers = edges[1:]
    else:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
        edges = np.unique(np.quantile(p, quantiles))
        if edges.size == 1:
            single_edge = float(edges[0])
            return _BinAssignment(
                bin_ids=np.zeros(p.shape[0], dtype=np.intp),
                lower_edges=(single_edge,),
                upper_edges=(single_edge,),
                n_non_empty_bins=1,
            )
        raw_ids = np.searchsorted(edges[1:-1], p, side="right")
        raw_lowers = edges[:-1]
        raw_uppers = edges[1:]

    non_empty_raw_ids, compact_ids = np.unique(raw_ids, return_inverse=True)
    lower_edges = tuple(float(raw_lowers[int(idx)]) for idx in non_empty_raw_ids)
    upper_edges = tuple(float(raw_uppers[int(idx)]) for idx in non_empty_raw_ids)
    return _BinAssignment(
        bin_ids=np.asarray(compact_ids, dtype=np.intp),
        lower_edges=lower_edges,
        upper_edges=upper_edges,
        n_non_empty_bins=len(lower_edges),
    )


@dataclass(frozen=True, slots=True)
class MurphyDecomposition:
    """Exact Murphy (1973) decomposition of the Brier Score with explicit within-bin residual.

    Satisfies the algebraic identity ``brier_score == reliability - resolution +
    uncertainty + within_bin_residual`` (with ``within_bin_residual == 0`` for
    ``strategy='exact'`` or forecasts constant within each bin).
    """

    brier_score: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin_residual: float
    brier_binned: float
    base_rate: float
    n_obs: int
    n_non_empty_bins: int
    strategy: BinningStrategy


@dataclass(frozen=True, slots=True)
class KLKellyBridgeResult:
    """Summary of the algebraic identity between Bernoulli KL-divergence and frictionless Kelly.

    Under fair frictionless odds at market price ``p_mkt``, optimal Kelly sizing on
    the favorable side produces expected log-wealth growth ``Delta_G_Kelly(p_true, p_mkt)``
    equal to ``D_KL(p_true || p_mkt)`` in nats, and ``H(p_true, p_mkt) == H(p_true) + D_KL``.
    """

    mean_cross_entropy: float
    mean_entropy: float
    mean_kl_divergence: float
    mean_kelly_growth_rate: float
    max_abs_bridge_gap: float


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """Summary statistics for a single non-empty reliability diagram bin."""

    bin_index: int
    lower_edge: float
    upper_edge: float
    count: int
    weight: float
    mean_pred: float
    empirical_freq: float
    abs_gap: float
    std_err: float


@dataclass(frozen=True, slots=True)
class ReliabilityCurve:
    """Binned reliability curve and summary calibration errors (ECE, MCE, RMSCE).

    Empty bins are omitted from ``bins``, so every entry has ``count >= 1`` and
    finite statistics, and ``sum(b.weight for b in bins) == 1.0``.
    """

    strategy: ReliabilityStrategy
    n_bins_requested: int
    bins: tuple[ReliabilityBin, ...]
    n_obs: int
    ece: float
    mce: float
    rmsce: float


@dataclass(frozen=True, slots=True)
class SpiegelhalterResult:
    """Result of the Spiegelhalter (1986) two-sided z-test for global calibration.

    When ``variance_null <= 1e-30`` (e.g., all ``p == 0.5`` or all ``p in {0, 1}``),
    ``is_degenerate`` is ``True``, ``std_null`` is ``0.0``, and ``z_stat`` / ``p_value``
    are ``nan``.
    """

    brier_score: float
    expected_brier_null: float
    variance_null: float
    std_null: float
    z_stat: float
    p_value: float
    is_degenerate: bool
    n_obs: int


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Cluster-bootstrap point estimate, standard error, and percentile confidence interval."""

    estimate: float
    bootstrap_mean: float
    std_error: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_obs: int
    n_clusters: int
    n_resamples: int
    seed: int


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Unified calibration evaluation bundle with event-level cluster-bootstrap CIs."""

    n_obs: int
    n_clusters: int
    brier: BootstrapCI
    log_loss: BootstrapCI
    ece_uniform: BootstrapCI
    ece_quantile: BootstrapCI
    murphy_uniform: MurphyDecomposition
    murphy_exact: MurphyDecomposition
    reliability_uniform: ReliabilityCurve
    reliability_quantile: ReliabilityCurve
    spiegelhalter: SpiegelhalterResult
