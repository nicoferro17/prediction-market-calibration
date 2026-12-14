"""Week 5 Block 3: Reproducible publication-grade EDA figures for calibration & FLB.

Generates exactly 4 deterministic PNG figures under ``reports/figures/`` comparing
Polymarket and Kalshi separately (never pooled) from the Pillar 1 sanitized
historical Parquet datasets and ``reports/eda_artifacts/02_flb_stratified.json``.

Run with:
    uv run python research/03_plot_eda.py --download-hf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pm_quant.evaluation import (  # noqa: E402
    cluster_bootstrap_metric,
    reliability_curve,
)
from pm_quant.ingest.backfill_guards import TAU_BUCKET_ORDER  # noqa: E402
from pm_quant.ingest.schemas import Venue  # noqa: E402
from research.eda_common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    VENUES,
    VOLUME_TIER_ORDER,
    assess_power,
    enrich_venue_eda_frame,
    load_venue_eda_frame,
)

DEFAULT_METRICS_JSON: Final[Path] = Path("reports/eda_artifacts/02_flb_stratified.json")
DEFAULT_OUT_DIR: Final[Path] = Path("reports/figures")

FIGURE_DPI: Final[int] = 180
PNG_METADATA: Final[dict[str, str | None]] = {
    "CreationDate": None,
    "Software": "pm-quant",
}

VENUE_COLORS: Final[dict[Venue, str]] = {
    "polymarket": "#1f77b4",
    "kalshi": "#d95f02",
}
VENUE_LABELS: Final[dict[Venue, str]] = {
    "polymarket": "Polymarket",
    "kalshi": "Kalshi",
}
REF_LINE_COLOR: Final[str] = "#555555"
BIAS_MARKER_COLOR: Final[str] = "#222222"
LOW_POWER_ALPHA: Final[float] = 0.42
LOW_POWER_HATCH: Final[str] = "//"

FIG01_NAME: Final[str] = "fig01_reliability_venue_comparison.png"
FIG02_NAME: Final[str] = "fig02_flb_by_category_and_structure.png"
FIG03_NAME: Final[str] = "fig03_flb_by_volume_and_tau.png"
FIG04_NAME: Final[str] = "fig04_tail_asymmetry_yes_no.png"

EXPECTED_FIGURES: Final[tuple[str, ...]] = (
    FIG01_NAME,
    FIG02_NAME,
    FIG03_NAME,
    FIG04_NAME,
)

PROBABILITY_ZONES: Final[tuple[tuple[str, float, float, bool, str], ...]] = (
    ("longshot_yes", 0.01, 0.20, False, "[0.01, 0.20)"),
    ("mid_low", 0.20, 0.50, False, "[0.20, 0.50)"),
    ("mid_high", 0.50, 0.80, False, "[0.50, 0.80)"),
    ("favorite_yes", 0.80, 0.99, True, "[0.80, 0.99]"),
)

# Colorblind-safe Okabe-Ito / Dark2 accents for macro-driver series in Figure 4.
POLYMARKET_DRIVERS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("politics", "Politics", "#009e73", "s"),
    ("non_politics", "Non-politics", "#cc79a7", "^"),
)
KALSHI_DRIVERS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("sports", "Sports", "#0072b2", "s"),
    ("economics", "Economics", "#cc79a7", "^"),
    ("weather", "Weather", "#009e73", "D"),
)

_CATEGORY_DISPLAY: Final[dict[str, str]] = {
    "politics": "Politics",
    "sports": "Sports",
    "economics": "Economics",
    "weather": "Weather",
    "finance": "Finance",
    "other_categories": "Other categories",
    "neg_risk_bracket": "Neg-risk bracket",
    "standalone_binary": "Standalone binary",
    "sports_head_to_head": "Sports head-to-head",
    "threshold_or_bracket": "Threshold / bracket",
}

_VOLUME_DISPLAY: Final[dict[str, str]] = {
    "low_vol": "Low",
    "mid_vol": "Mid",
    "high_vol": "High",
}


def configure_style() -> None:
    """Apply a unified, clean, publication-grade matplotlib style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "figure.titlesize": 12.5,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "grid.color": "#888888",
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _style_axis(ax: Axes) -> None:
    """Ensure top and right spines are hidden on an axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_figure(fig: Figure, out_path: Path) -> Path:
    """Save figure deterministically at 180 DPI and close it."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=FIGURE_DPI,
        format="png",
        metadata=PNG_METADATA,
    )
    plt.close(fig)
    return out_path


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _signed_bias_metric(y: NDArray[np.float64], p: NDArray[np.float64]) -> float:
    return float(np.mean(y - p))


def _filter_probability_zone(
    df: pl.DataFrame,
    low: float,
    high: float,
    inclusive_high: bool,
) -> pl.DataFrame:
    p_col = pl.col("p_mkt").cast(pl.Float64)
    upper = p_col <= high if inclusive_high else p_col < high
    return df.filter((p_col >= low) & upper)


def plot_fig01_reliability_venue_comparison(
    frames: Mapping[Venue, pl.DataFrame],
    metrics: Mapping[str, Any],
    out_dir: Path,
) -> Path:
    """Fig 1 (2x2): 10-bin quantile reliability diagrams (top) & p_mkt histograms (bottom)."""
    configure_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.6, 7.6),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
    )
    fig.suptitle(
        "Calibration Reliability and Market-Price Sharpness by Venue",
    )

    hist_edges = np.linspace(0.0, 1.0, 21)
    max_hist_share = 0.0
    hist_shares: dict[Venue, NDArray[np.float64]] = {}
    for venue in VENUES:
        p_arr = frames[venue]["p_mkt"].cast(pl.Float64).to_numpy()
        counts, _ = np.histogram(p_arr, bins=hist_edges)
        shares = counts.astype(np.float64) / max(float(p_arr.size), 1.0)
        hist_shares[venue] = shares
        if shares.size > 0:
            max_hist_share = max(max_hist_share, float(np.max(shares)))

    hist_ylim = max(0.15, max_hist_share * 1.24)

    for col_idx, venue in enumerate(VENUES):
        ax_rel = axes[0, col_idx]
        ax_hist = axes[1, col_idx]
        _style_axis(ax_rel)
        _style_axis(ax_hist)

        color = VENUE_COLORS[venue]
        label = VENUE_LABELS[venue]
        df = frames[venue]
        y_arr = df["outcome_y"].cast(pl.Float64).to_numpy()
        p_arr = df["p_mkt"].cast(pl.Float64).to_numpy()

        curve = reliability_curve(y_arr, p_arr, n_bins=10, strategy="quantile")
        xs = np.array([b.mean_pred for b in curve.bins], dtype=np.float64)
        ys = np.array([b.empirical_freq for b in curve.bins], dtype=np.float64)
        ses = np.array([b.std_err for b in curve.bins], dtype=np.float64)
        half_ci = 1.96 * ses
        yerr_low = np.minimum(half_ci, ys)
        yerr_high = np.minimum(half_ci, 1.0 - ys)

        ax_rel.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color=REF_LINE_COLOR,
            linewidth=1.2,
            label="Perfect calibration (y = x)",
            zorder=2,
        )
        ax_rel.errorbar(
            xs,
            ys,
            yerr=np.vstack([yerr_low, yerr_high]),
            fmt="o-",
            color=color,
            ecolor=color,
            elinewidth=1.25,
            capsize=3.0,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            linewidth=1.6,
            label="10-bin quantile mean (95% i.i.d. binom. CI)",
            zorder=3,
        )
        ax_rel.set_xlim(-0.02, 1.02)
        ax_rel.set_ylim(-0.02, 1.02)
        ax_rel.set_title(f"{label} — Reliability Diagram")
        ax_rel.set_xlabel("Mean Market Price (p_mkt)")
        ax_rel.set_ylabel("Empirical Outcome Frequency" if col_idx == 0 else "")
        ax_rel.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

        vo = metrics.get("venues", {}).get(venue, {}).get("venue_overall", {})
        n_obs = vo.get("N", int(y_arr.size))
        n_clusters = vo.get("G", "?")
        brier_est = _as_float((vo.get("brier") or {}).get("estimate"))
        ece_q_est = _as_float((vo.get("ece_quantile") or {}).get("estimate"))
        if ece_q_est is None:
            ece_q_est = curve.ece
        flb = vo.get("logit_flb") or {}
        alpha_est = _as_float(flb.get("alpha"))
        beta_est = _as_float(flb.get("beta"))

        brier_txt = f"{brier_est:.4f}" if brier_est is not None else "N/A"
        ece_txt = f"{ece_q_est:.4f}" if ece_q_est is not None else "N/A"
        alpha_txt = f"{alpha_est:+.3f}" if alpha_est is not None else "N/A"
        beta_txt = f"{beta_est:.3f}" if beta_est is not None else "N/A"
        box_text = (
            f"N = {n_obs}, G = {n_clusters}\n"
            f"Brier = {brier_txt}\n"
            f"ECE_q = {ece_txt}\n"
            f"α = {alpha_txt}, β = {beta_txt}"
        )
        ax_rel.text(
            0.03,
            0.97,
            box_text,
            transform=ax_rel.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            family="monospace",
            bbox={
                "boxstyle": "round,pad=0.38",
                "facecolor": "white",
                "edgecolor": "#bbbbbb",
                "alpha": 0.94,
            },
            zorder=4,
        )

        # Bottom row: normalized histogram of p_mkt showing sharpness (RES).
        bin_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
        bin_width = float(hist_edges[1] - hist_edges[0]) * 0.9
        ax_hist.bar(
            bin_centers,
            hist_shares[venue],
            width=bin_width,
            color=color,
            alpha=0.80,
            edgecolor="white",
            linewidth=0.6,
        )
        ax_hist.set_xlim(-0.02, 1.02)
        ax_hist.set_ylim(0.0, hist_ylim)
        ax_hist.set_xlabel("Market Price (p_mkt)")
        ax_hist.set_ylabel("Share of Markets" if col_idx == 0 else "")

        murphy_unif = vo.get("murphy_uniform") or {}
        res_unif = _as_float(murphy_unif.get("resolution"))
        unc_unif = _as_float(murphy_unif.get("uncertainty"))
        if res_unif is not None and unc_unif is not None:
            res_txt = f"Sharpness RES = {res_unif:.3f} (UNC = {unc_unif:.3f})"
        elif res_unif is not None:
            res_txt = f"Sharpness RES = {res_unif:.3f}"
        else:
            res_txt = f"Price std = {float(np.std(p_arr)):.3f}"

        ax_hist.text(
            0.50,
            0.93,
            res_txt,
            transform=ax_hist.transAxes,
            ha="center",
            va="top",
            fontsize=8.6,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "#cccccc",
                "alpha": 0.92,
            },
        )

    return _save_figure(fig, out_dir / FIG01_NAME)


def _select_category_and_structure_rows(
    venue: Venue,
    venue_metrics: Mapping[str, Any],
) -> tuple[list[tuple[str, Mapping[str, Any]]], list[tuple[str, Mapping[str, Any]]]]:
    """Select ordered category rows and structural subclass rows for Figure 2."""
    by_cat: Mapping[str, Any] = venue_metrics.get("by_category") or {}
    if venue == "polymarket":
        preferred_cats = ["politics", "sports", "other_categories"]
    else:
        preferred_cats = ["sports", "weather", "economics"]

    cat_rows: list[tuple[str, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for key in preferred_cats:
        if key in by_cat and isinstance(by_cat[key], Mapping):
            cat_rows.append((key, by_cat[key]))
            seen.add(key)

    for key in sorted(by_cat.keys()):
        if key in seen:
            continue
        entry = by_cat[key]
        if not isinstance(entry, Mapping):
            continue
        if entry.get("power_status") != "insufficient":
            cat_rows.append((key, entry))
            seen.add(key)

    # Fallback if all categories are insufficient (e.g., tiny synthetic fixture).
    if not cat_rows:
        for key in sorted(by_cat.keys()):
            entry = by_cat[key]
            if isinstance(entry, Mapping):
                cat_rows.append((key, entry))

    by_struct: Mapping[str, Any] = (venue_metrics.get("by_contract_type") or {}).get(
        "structural_subclass"
    ) or {}
    if venue == "polymarket":
        preferred_struct = ["neg_risk_bracket", "standalone_binary"]
    else:
        preferred_struct = ["sports_head_to_head", "threshold_or_bracket"]

    struct_rows: list[tuple[str, Mapping[str, Any]]] = []
    seen_struct: set[str] = set()
    for key in preferred_struct:
        if key in by_struct and isinstance(by_struct[key], Mapping):
            struct_rows.append((key, by_struct[key]))
            seen_struct.add(key)
    for key in sorted(by_struct.keys()):
        if key not in seen_struct and isinstance(by_struct[key], Mapping):
            struct_rows.append((key, by_struct[key]))

    return cat_rows, struct_rows


def plot_fig02_flb_by_category_and_structure(
    metrics: Mapping[str, Any],
    out_dir: Path,
) -> Path:
    """Fig 2 (1x2): Signed calibration gap (95% cluster-bootstrap CI) by category & structure."""
    configure_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.4, 5.4),
        constrained_layout=True,
    )
    fig.suptitle(
        "Signed Calibration Gap by Canonical Category and Contract Structure "
        "(95% Cluster-Bootstrap CI)",
    )

    for col_idx, venue in enumerate(VENUES):
        ax = axes[col_idx]
        _style_axis(ax)

        color = VENUE_COLORS[venue]
        venue_metrics = metrics.get("venues", {}).get(venue, {})
        cat_rows, struct_rows = _select_category_and_structure_rows(venue, venue_metrics)

        rows: list[tuple[str, Mapping[str, Any]]] = []
        y_positions: list[float] = []
        cursor = 0.0
        for item in cat_rows:
            rows.append(item)
            y_positions.append(cursor)
            cursor += 1.0

        divider_y: float | None = None
        if cat_rows and struct_rows:
            divider_y = cursor - 0.25
            cursor += 0.55

        for item in struct_rows:
            rows.append(item)
            y_positions.append(cursor)
            cursor += 1.0

        ax.axvline(0.0, color=REF_LINE_COLOR, linestyle="--", linewidth=1.1, zorder=1)

        min_x = -0.05
        max_x = 0.05
        bar_rights: list[float] = []
        annotations: list[str] = []

        for y_pos, (_key, entry) in zip(y_positions, rows, strict=True):
            status = str(entry.get("power_status", "ok"))
            n_obs = int(entry.get("N", 0))
            n_clusters = int(entry.get("G", 0))
            bias = _as_float(entry.get("signed_bias"))
            ci = entry.get("signed_bias_ci95") or {}
            ci_low = _as_float(ci.get("ci_low"))
            ci_high = _as_float(ci.get("ci_high"))
            flb = entry.get("logit_flb") or {}
            beta = _as_float(flb.get("beta"))

            is_low_power = status == "low_power"
            is_insufficient = status == "insufficient"

            if bias is not None and not is_insufficient:
                alpha = LOW_POWER_ALPHA if is_low_power else 0.85
                hatch = LOW_POWER_HATCH if is_low_power else None
                ax.barh(
                    y_pos,
                    bias,
                    height=0.56,
                    color=color,
                    alpha=alpha,
                    edgecolor=color,
                    linewidth=1.0,
                    hatch=hatch,
                    zorder=2,
                )
                right_edge = max(0.0, bias)
                left_edge = min(0.0, bias)
                if ci_low is not None and ci_high is not None:
                    err_low = max(0.0, bias - ci_low)
                    err_high = max(0.0, ci_high - bias)
                    ax.errorbar(
                        bias,
                        y_pos,
                        xerr=[[err_low], [err_high]],
                        fmt="none",
                        ecolor=BIAS_MARKER_COLOR,
                        elinewidth=1.25,
                        capsize=3.0,
                        zorder=3,
                    )
                    right_edge = max(right_edge, ci_high)
                    left_edge = min(left_edge, ci_low)
                min_x = min(min_x, left_edge)
                max_x = max(max_x, right_edge)
                bar_rights.append(right_edge)
            else:
                bar_rights.append(0.0)

            parts = [f"N={n_obs}, G={n_clusters}"]
            if n_clusters >= 20 and beta is not None and not is_insufficient:
                parts.append(f"β̂={beta:.2f}")
            if is_low_power:
                parts.append("[LOW POWER]")
            elif is_insufficient:
                parts.append("[INSUFFICIENT]")
            annotations.append(" | ".join(parts))

        span = max(max_x - min_x, 0.14)
        left_lim = min_x - 0.10 * span
        right_lim = max_x + 0.82 * span
        text_offset = 0.03 * span

        for y_pos, right_edge, note in zip(y_positions, bar_rights, annotations, strict=True):
            ax.text(
                right_edge + text_offset,
                y_pos,
                note,
                va="center",
                ha="left",
                fontsize=8.0,
                color="#222222",
            )

        if divider_y is not None:
            ax.axhline(divider_y, color="#cccccc", linestyle="-", linewidth=0.9, zorder=1)
            ax.text(
                left_lim + 0.02 * (right_lim - left_lim),
                divider_y - 0.18,
                "Categories",
                va="bottom",
                ha="left",
                fontsize=7.6,
                style="italic",
                color="#666666",
            )
            ax.text(
                left_lim + 0.02 * (right_lim - left_lim),
                divider_y + 0.18,
                "Structure",
                va="top",
                ha="left",
                fontsize=7.6,
                style="italic",
                color="#666666",
            )

        y_labels = [_CATEGORY_DISPLAY.get(k, k.replace("_", " ").title()) for k, _ in rows]
        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels)
        max_y_pos = max(y_positions) if y_positions else 1.0
        ax.set_ylim(max_y_pos + 1.05, -0.65)
        ax.set_xlim(left_lim, right_lim)
        ax.set_xlabel("Signed Calibration Gap: mean(y − p_mkt)")
        ax.set_title(f"{VENUE_LABELS[venue]}")

        legend_handles = [
            Patch(
                facecolor=color, edgecolor=color, alpha=0.85, label="Adequate power (N≥30, G≥20)"
            ),
            Patch(
                facecolor=color,
                edgecolor=color,
                alpha=LOW_POWER_ALPHA,
                hatch=LOW_POWER_HATCH,
                label="[LOW POWER] (N<30 or G<20)",
            ),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            frameon=True,
            framealpha=0.92,
            edgecolor="#cccccc",
            fontsize=7.6,
        )

    return _save_figure(fig, out_dir / FIG02_NAME)


def _plot_ece_and_bias_panel(
    ax: Axes,
    *,
    venue: Venue,
    keys: Sequence[str],
    entries: Mapping[str, Any],
    x_labels: Sequence[str],
    title: str,
    show_ylabel: bool,
) -> None:
    """Plot grouped ECE_q bars and signed-bias point-whiskers with 95% CIs on one axis."""
    _style_axis(ax)
    color = VENUE_COLORS[venue]
    xs = np.arange(len(keys), dtype=np.float64)
    bar_offset = -0.17
    bias_offset = 0.17
    bar_width = 0.30

    ax.axhline(0.0, color=REF_LINE_COLOR, linestyle="--", linewidth=1.1, zorder=1)

    y_min = -0.05
    y_max = 0.12

    for idx, key in enumerate(keys):
        entry = entries.get(key)
        if not isinstance(entry, Mapping):
            continue

        status = str(entry.get("power_status", "insufficient"))
        n_obs = int(entry.get("N", 0))
        n_clusters = int(entry.get("G", 0))
        is_low_power = status == "low_power"
        is_insufficient = status == "insufficient"

        if is_insufficient:
            ax.text(
                xs[idx],
                0.025,
                f"[INSUFFICIENT]\nN={n_obs}, G={n_clusters}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#666666",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#f5f5f5",
                    "edgecolor": "#cccccc",
                    "alpha": 0.9,
                },
                zorder=4,
            )
            continue

        ece_obj = entry.get("ece_quantile") or {}
        ece_est = _as_float(ece_obj.get("estimate"))
        ece_lo = _as_float(ece_obj.get("ci_low"))
        ece_hi = _as_float(ece_obj.get("ci_high"))

        bias_est = _as_float(entry.get("signed_bias"))
        bias_ci = entry.get("signed_bias_ci95") or {}
        bias_lo = _as_float(bias_ci.get("ci_low"))
        bias_hi = _as_float(bias_ci.get("ci_high"))

        top_for_badge = 0.0
        if ece_est is not None:
            ax.bar(
                xs[idx] + bar_offset,
                ece_est,
                width=bar_width,
                color=color,
                alpha=LOW_POWER_ALPHA if is_low_power else 0.84,
                edgecolor=color,
                linewidth=1.0,
                hatch=LOW_POWER_HATCH if is_low_power else None,
                zorder=2,
            )
            top_for_badge = max(top_for_badge, ece_est)
            if ece_lo is not None and ece_hi is not None:
                ax.errorbar(
                    xs[idx] + bar_offset,
                    ece_est,
                    yerr=[[max(0.0, ece_est - ece_lo)], [max(0.0, ece_hi - ece_est)]],
                    fmt="none",
                    ecolor="#333333",
                    elinewidth=1.15,
                    capsize=2.8,
                    zorder=3,
                )
                y_max = max(y_max, ece_hi)
                top_for_badge = max(top_for_badge, ece_hi)
            else:
                y_max = max(y_max, ece_est)

        if bias_est is not None:
            marker_face = "white" if is_low_power else BIAS_MARKER_COLOR
            yerr_arg: list[list[float]] | None = None
            if bias_lo is not None and bias_hi is not None:
                yerr_arg = [[max(0.0, bias_est - bias_lo)], [max(0.0, bias_hi - bias_est)]]
                y_min = min(y_min, bias_lo)
                y_max = max(y_max, bias_hi)
                top_for_badge = max(top_for_badge, bias_hi)
            else:
                y_min = min(y_min, bias_est)
                y_max = max(y_max, bias_est)
            ax.errorbar(
                xs[idx] + bias_offset,
                bias_est,
                yerr=yerr_arg,
                fmt="D",
                color=BIAS_MARKER_COLOR,
                markerfacecolor=marker_face,
                markeredgecolor=BIAS_MARKER_COLOR,
                markersize=5.2,
                elinewidth=1.25,
                capsize=2.8,
                zorder=4,
            )

        if is_low_power:
            ax.text(
                xs[idx],
                top_for_badge + 0.025,
                "[LOW POWER]",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#555555",
            )
            y_max = max(y_max, top_for_badge + 0.065)

    pad_top = max(0.08, (y_max - y_min) * 0.34)
    pad_bot = max(0.04, (y_max - y_min) * 0.12)
    ax.set_ylim(y_min - pad_bot, y_max + pad_top)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.set_title(title)
    if show_ylabel:
        ax.set_ylabel("Probability-Point Error / Bias")

    handles = [
        Patch(facecolor=color, edgecolor=color, alpha=0.84, label="ECE_q (95% CI)"),
        Line2D(
            [0],
            [0],
            marker="D",
            color=BIAS_MARKER_COLOR,
            linestyle="none",
            markersize=5.2,
            label="Signed bias mean(y−p) (95% CI)",
        ),
        Patch(
            facecolor=color,
            edgecolor=color,
            alpha=LOW_POWER_ALPHA,
            hatch=LOW_POWER_HATCH,
            label="[LOW POWER] stratum",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
        fontsize=7.4,
    )


def plot_fig03_flb_by_volume_and_tau(
    metrics: Mapping[str, Any],
    out_dir: Path,
) -> Path:
    """Fig 3 (2x2): ECE_q and signed bias by volume tertile (top) & tau bucket (bottom)."""
    configure_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.8, 8.2),
        constrained_layout=True,
    )
    fig.suptitle(
        "Calibration Error (ECE_q) and Signed Bias by Volume Tertile and Time-to-Resolution (τ)",
    )

    for col_idx, venue in enumerate(VENUES):
        venue_metrics = metrics.get("venues", {}).get(venue, {})
        vol_section: Mapping[str, Any] = venue_metrics.get("by_volume_tier") or {}
        sens = vol_section.get("sensitivity_excluding_truncated") or {}
        excluded_by_tier = sens.get("excluded_by_original_tier") or {}

        vol_labels: list[str] = []
        for tier in VOLUME_TIER_ORDER:
            entry = vol_section.get(tier) or {}
            n_obs = int(entry.get("N", 0))
            base = f"{_VOLUME_DISPLAY[tier]}\nN={n_obs}"
            if venue == "polymarket" and n_obs > 0 and tier in excluded_by_tier:
                pct_trunc = 100.0 * float(excluded_by_tier[tier]) / float(n_obs)
                base += f"\n({pct_trunc:.0f}% trunc.)"
            vol_labels.append(base)

        vol_title = f"{VENUE_LABELS[venue]} — Within-Venue Volume Tertile"
        if venue == "polymarket":
            excl_pct = _as_float(sens.get("excluded_pct"))
            if excl_pct is not None and excl_pct > 0.0:
                vol_title += f" ({excl_pct:.1f}% trunc. overall)"

        _plot_ece_and_bias_panel(
            axes[0, col_idx],
            venue=venue,
            keys=VOLUME_TIER_ORDER,
            entries=vol_section,
            x_labels=vol_labels,
            title=vol_title,
            show_ylabel=(col_idx == 0),
        )

        tau_section: Mapping[str, Any] = venue_metrics.get("by_tau_bucket") or {}
        tau_labels: list[str] = []
        for bucket in TAU_BUCKET_ORDER:
            entry = tau_section.get(bucket) or {}
            n_obs = int(entry.get("N", 0))
            n_clusters = int(entry.get("G", 0))
            tau_labels.append(f"{bucket}\nN={n_obs}, G={n_clusters}")

        _plot_ece_and_bias_panel(
            axes[1, col_idx],
            venue=venue,
            keys=TAU_BUCKET_ORDER,
            entries=tau_section,
            x_labels=tau_labels,
            title=f"{VENUE_LABELS[venue]} — Time-to-Resolution (τ) Bucket",
            show_ylabel=(col_idx == 0),
        )

    return _save_figure(fig, out_dir / FIG03_NAME)


def _compute_zone_driver_stats(
    df: pl.DataFrame,
    *,
    seed: int,
    n_resamples: int,
) -> list[dict[str, Any]]:
    """Compute signed gap (o_bar - p_bar) and 95% cluster-bootstrap CI per probability zone."""
    out: list[dict[str, Any]] = []
    for zone_name, low, high, inc_high, zone_label in PROBABILITY_ZONES:
        sub = _filter_probability_zone(df, low, high, inc_high)
        n_obs = sub.height
        n_clusters = int(sub["cluster_id"].n_unique()) if n_obs > 0 else 0
        power = assess_power(n_obs, n_clusters)

        if n_obs == 0:
            out.append(
                {
                    "zone": zone_name,
                    "label": zone_label,
                    "N": 0,
                    "G": 0,
                    "power_status": "insufficient",
                    "signed_bias": None,
                    "ci_low": None,
                    "ci_high": None,
                }
            )
            continue

        y_arr = sub["outcome_y"].cast(pl.Float64).to_numpy()
        p_arr = sub["p_mkt"].cast(pl.Float64).to_numpy()
        bias = float(np.mean(y_arr - p_arr))

        ci_low: float | None = None
        ci_high: float | None = None
        if power.status != "insufficient":
            ci = cluster_bootstrap_metric(
                y_arr,
                p_arr,
                sub["cluster_id"].to_list(),
                _signed_bias_metric,
                n_resamples=n_resamples,
                seed=seed,
            )
            ci_low = float(ci.ci_low)
            ci_high = float(ci.ci_high)

        out.append(
            {
                "zone": zone_name,
                "label": zone_label,
                "N": n_obs,
                "G": n_clusters,
                "power_status": power.status,
                "signed_bias": bias,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return out


def plot_fig04_tail_asymmetry_yes_no(
    frames: Mapping[Venue, pl.DataFrame],
    metrics: Mapping[str, Any],
    out_dir: Path,
    *,
    seed: int = 42,
    n_resamples: int = 2000,
) -> Path:
    """Fig 4 (1x2): Signed gap across 4 probability zones by venue & macro-driver."""
    configure_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.2, 5.3),
        constrained_layout=True,
    )

    poly_non_yn = int(
        (
            (
                (metrics.get("venues", {}).get("polymarket", {}).get("by_contract_type") or {}).get(
                    "is_yes_no_audit"
                )
                or {}
            ).get("symmetric_non_yes_no")
            or {}
        ).get("N", 0)
    )
    kalshi_non_yn = int(
        (
            (
                (metrics.get("venues", {}).get("kalshi", {}).get("by_contract_type") or {}).get(
                    "is_yes_no_audit"
                )
                or {}
            ).get("symmetric_non_yes_no")
            or {}
        ).get("N", 0)
    )
    yn_note = (
        f"Note: is_yes_no=False is under-sampled "
        f"(N={poly_non_yn} Polymarket, N={kalshi_non_yn} Kalshi)"
    )

    fig.suptitle(
        "Probability-Zone Signed Calibration Gap (ō − p̄) by Venue and Macro-Driver",
    )

    zone_x = np.arange(len(PROBABILITY_ZONES), dtype=np.float64)
    zone_tick_labels = [z[4] for z in PROBABILITY_ZONES]

    for col_idx, venue in enumerate(VENUES):
        ax = axes[col_idx]
        _style_axis(ax)
        ax.axhline(0.0, color=REF_LINE_COLOR, linestyle="--", linewidth=1.1, zorder=1)

        venue_color = VENUE_COLORS[venue]
        df_enriched = enrich_venue_eda_frame(frames[venue])
        zones_json = metrics.get("venues", {}).get(venue, {}).get("probability_zones") or {}

        # Build series list: overall venue first, then macro-drivers.
        series_specs: list[tuple[str, str, str, list[dict[str, Any]], float]] = []

        overall_stats: list[dict[str, Any]] = []
        for zone_name, _, _, _, zone_label in PROBABILITY_ZONES:
            z_entry = zones_json.get(zone_name) or {}
            ci_obj = z_entry.get("signed_bias_ci95") or {}
            overall_stats.append(
                {
                    "zone": zone_name,
                    "label": zone_label,
                    "N": int(z_entry.get("N", 0)),
                    "G": int(z_entry.get("G", 0)),
                    "power_status": str(z_entry.get("power_status", "insufficient")),
                    "signed_bias": _as_float(z_entry.get("signed_bias")),
                    "ci_low": _as_float(ci_obj.get("ci_low")),
                    "ci_high": _as_float(ci_obj.get("ci_high")),
                }
            )
        series_specs.append(
            (f"{VENUE_LABELS[venue]} overall", venue_color, "o", overall_stats, 2.0)
        )

        if venue == "polymarket":
            for drv_key, drv_label, drv_color, drv_marker in POLYMARKET_DRIVERS:
                if drv_key == "politics":
                    sub = df_enriched.filter(pl.col("canonical_category") == "politics")
                else:
                    sub = df_enriched.filter(pl.col("canonical_category") != "politics")
                stats = _compute_zone_driver_stats(sub, seed=seed, n_resamples=n_resamples)
                series_specs.append((drv_label, drv_color, drv_marker, stats, 1.35))
        else:
            for drv_key, drv_label, drv_color, drv_marker in KALSHI_DRIVERS:
                sub = df_enriched.filter(pl.col("canonical_category") == drv_key)
                stats = _compute_zone_driver_stats(sub, seed=seed, n_resamples=n_resamples)
                series_specs.append((drv_label, drv_color, drv_marker, stats, 1.35))

        n_series = len(series_specs)
        offsets = np.linspace(-0.18, 0.18, n_series)
        y_min = -0.10
        y_max = 0.10

        for s_idx, (s_label, s_color, s_marker, stats_list, lw) in enumerate(series_specs):
            dx = float(offsets[s_idx])
            xs_line: list[float] = []
            ys_line: list[float] = []
            for z_idx, st in enumerate(stats_list):
                bias = st["signed_bias"]
                if bias is None:
                    continue
                status = st["power_status"]
                x_pt = float(zone_x[z_idx]) + dx
                if status != "insufficient":
                    xs_line.append(x_pt)
                    ys_line.append(bias)

                ci_lo = st["ci_low"]
                ci_hi = st["ci_high"]
                is_low = status == "low_power"
                is_insuff = status == "insufficient"

                if is_insuff:
                    ax.plot(
                        x_pt,
                        bias,
                        marker=s_marker,
                        color=s_color,
                        markerfacecolor="white",
                        markeredgecolor=s_color,
                        markersize=4.5,
                        alpha=0.45,
                        linestyle="none",
                        zorder=3,
                    )
                    y_min = min(y_min, bias)
                    y_max = max(y_max, bias)
                else:
                    yerr_arg: list[list[float]] | None = None
                    if ci_lo is not None and ci_hi is not None:
                        yerr_arg = [[max(0.0, bias - ci_lo)], [max(0.0, ci_hi - bias)]]
                        y_min = min(y_min, ci_lo)
                        y_max = max(y_max, ci_hi)
                    else:
                        y_min = min(y_min, bias)
                        y_max = max(y_max, bias)
                    ax.errorbar(
                        x_pt,
                        bias,
                        yerr=yerr_arg,
                        fmt=s_marker,
                        color=s_color,
                        markerfacecolor="white" if is_low else s_color,
                        markeredgecolor=s_color,
                        markersize=5.8 if s_idx == 0 else 5.0,
                        elinewidth=1.35 if s_idx == 0 else 1.05,
                        capsize=2.6,
                        alpha=0.58 if is_low else 0.92,
                        zorder=4 if s_idx == 0 else 3,
                    )

            if len(xs_line) >= 2:
                ax.plot(
                    xs_line,
                    ys_line,
                    color=s_color,
                    linewidth=lw,
                    linestyle="-" if s_idx == 0 else "--",
                    alpha=0.88 if s_idx == 0 else 0.70,
                    zorder=2,
                )

            # Proxy handle for clean legend.
            ax.plot(
                [],
                [],
                marker=s_marker,
                color=s_color,
                linewidth=lw,
                linestyle="-" if s_idx == 0 else "--",
                markersize=5.4,
                label=s_label,
            )

        # Add legend entry for hollow markers (low_power / insufficient) and is_yes_no note.
        ax.plot(
            [],
            [],
            marker="o",
            color="#666666",
            markerfacecolor="white",
            linestyle="none",
            markersize=5.0,
            label="Hollow = [LOW POWER] / insuff. (no CI)",
        )
        ax.plot([], [], linestyle="none", label=yn_note)

        span = max(y_max - y_min, 0.20)
        if venue == "polymarket":
            ax.set_ylim(y_min - 0.14 * span, y_max + 0.42 * span)
        else:
            ax.set_ylim(y_min - 0.34 * span, y_max + 0.14 * span)
        ax.set_xticks(zone_x)
        ax.set_xticklabels(zone_tick_labels)
        ax.set_xlabel("Market Price Zone (p_mkt)")
        if col_idx == 0:
            ax.set_ylabel("Signed Calibration Gap: ō − p̄")
        ax.set_title(f"{VENUE_LABELS[venue]}")
        ax.legend(
            loc="lower left" if venue == "kalshi" else "upper left",
            frameon=True,
            framealpha=0.94,
            edgecolor="#cccccc",
            fontsize=7.4,
        )

    return _save_figure(fig, out_dir / FIG04_NAME)


def generate_all_eda_figures(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    metrics_json: Path | str = DEFAULT_METRICS_JSON,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    download_hf: bool = False,
    seed: int | None = None,
    n_resamples: int | None = None,
    downloader: Callable[..., str] | None = None,
) -> list[Path]:
    """Load sanitized venue frames + metrics JSON and generate all 4 EDA PNG figures."""
    metrics_path = Path(metrics_json)
    with metrics_path.open("r", encoding="utf-8") as fh:
        metrics: dict[str, Any] = json.load(fh)

    params = metrics.get("parameters") or {}
    resolved_seed = int(params.get("seed", 42)) if seed is None else seed
    resolved_resamples = (
        int(params.get("n_resamples", 2000)) if n_resamples is None else n_resamples
    )

    frames: dict[Venue, pl.DataFrame] = {}
    for venue in VENUES:
        frames[venue] = load_venue_eda_frame(
            venue,
            Path(data_dir),
            download_hf=download_hf,
            downloader=downloader,
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    return [
        plot_fig01_reliability_venue_comparison(frames, metrics, out_path),
        plot_fig02_flb_by_category_and_structure(metrics, out_path),
        plot_fig03_flb_by_volume_and_tau(metrics, out_path),
        plot_fig04_tail_asymmetry_yes_no(
            frames,
            metrics,
            out_path,
            seed=resolved_seed,
            n_resamples=resolved_resamples,
        ),
    ]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for the Week 5 Block 3 EDA plotting script."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate 4 reproducible, publication-grade PNG EDA figures comparing "
            "Polymarket and Kalshi calibration and FLB diagnostics."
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
        "--metrics-json",
        type=Path,
        default=DEFAULT_METRICS_JSON,
        help="Path to 02_flb_stratified.json artifact.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated PNG figures (default: reports/figures).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    downloader: Callable[..., str] | None = None,
) -> int:
    """CLI entrypoint returning exit code 0 on success."""
    args = build_parser().parse_args(argv)
    paths = generate_all_eda_figures(
        data_dir=args.data_dir,
        metrics_json=args.metrics_json,
        out_dir=args.out_dir,
        download_hf=args.download_hf,
        downloader=downloader,
    )
    for path in paths:
        size_kb = path.stat().st_size / 1024.0
        print(f"Wrote {path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
