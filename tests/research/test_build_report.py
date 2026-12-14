"""Offline unit tests for research/04_build_report.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SCRIPT_PATH = _REPO_ROOT / "research" / "04_build_report.py"
_SPEC = importlib.util.spec_from_file_location("research_04_build_report", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules["research_04_build_report"] = _MODULE
_SPEC.loader.exec_module(_MODULE)

PNG_STUB = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _ci(est: float, half: float = 0.03) -> dict[str, Any]:
    return {
        "estimate": est,
        "ci_low": est - half,
        "ci_high": est + half,
        "std_error": half / 1.96,
        "bootstrap_mean": est,
        "confidence_level": 0.95,
        "n_obs": 100,
        "n_clusters": 80,
        "n_resamples": 200,
        "seed": 42,
    }


def _coverage_entry(
    n_obs: int,
    n_clusters: int,
    status: str,
    *,
    o_bar: float = 0.45,
    p_bar: float = 0.46,
    truncated_pct: float = 0.0,
) -> dict[str, Any]:
    ratio = float(n_obs) / float(n_clusters) if n_clusters > 0 else 0.0
    return {
        "n_obs": n_obs,
        "n_clusters": n_clusters,
        "cluster_ratio": round(ratio, 6),
        "o_bar": o_bar,
        "p_bar": p_bar,
        "truncated_pct": truncated_pct,
        "power": {
            "n_obs": n_obs,
            "n_clusters": n_clusters,
            "cluster_ratio": round(ratio, 6),
            "status": status,
        },
    }


def _stratum(
    n_obs: int,
    n_clusters: int,
    status: str,
    *,
    bias: float | None = -0.015,
    brier: float = 0.14,
    ll: float = 0.42,
    ece_u: float = 0.05,
    ece_q: float = 0.04,
    alpha: float | None = 0.02,
    p_alpha: float = 0.72,
    beta: float | None = 1.12,
    p_beta: float = 0.25,
    spieg_z: float = -0.95,
    spieg_p: float = 0.34,
    rel: float = 0.008,
    res: float = 0.11,
    unc: float = 0.24,
    bss: float = 0.42,
) -> dict[str, Any]:
    ratio = float(n_obs) / float(n_clusters) if n_clusters > 0 else 0.0
    if status == "insufficient":
        return {
            "N": n_obs,
            "G": n_clusters,
            "cluster_ratio": round(ratio, 6),
            "power_status": "insufficient",
            "o_bar": 0.4 if n_obs > 0 else None,
            "p_bar": 0.42 if n_obs > 0 else None,
            "signed_bias": bias if n_obs > 0 else None,
            "signed_bias_ci95": None,
            "brier": None,
            "brier_skill_score": None,
            "log_loss": None,
            "ece_uniform": None,
            "ece_quantile": None,
            "mce_uniform": None,
            "rmsce_uniform": None,
            "spiegelhalter": None,
            "murphy_uniform": None,
            "murphy_exact": None,
            "logit_flb": None,
            "n_bins": None,
            "note": "Suppressed: insufficient sample/clusters",
        }

    glm_obj: dict[str, Any] | None
    if beta is not None and alpha is not None and n_clusters >= 20:
        glm_obj = {
            "alpha": alpha,
            "alpha_se": 0.15,
            "alpha_ci95": [alpha - 0.3, alpha + 0.3],
            "p_alpha_eq_0": p_alpha,
            "beta": beta,
            "beta_se": 0.12,
            "beta_ci95": [beta - 0.24, beta + 0.24],
            "wald_z_beta_eq_1": (beta - 1.0) / 0.12,
            "p_beta_eq_1": p_beta,
            "converged": True,
            "separation_detected": False,
            "exploratory_in_sample": True,
            "n_obs": n_obs,
            "n_clusters": n_clusters,
            "note": None,
        }
    else:
        glm_obj = None

    return {
        "N": n_obs,
        "G": n_clusters,
        "cluster_ratio": round(ratio, 6),
        "power_status": status,
        "o_bar": 0.45,
        "p_bar": 0.45 - (bias or 0.0),
        "signed_bias": bias,
        "signed_bias_ci95": _ci(bias, 0.04) if bias is not None else None,
        "brier": _ci(brier, 0.02),
        "brier_skill_score": bss,
        "log_loss": _ci(ll, 0.05),
        "ece_uniform": _ci(ece_u, 0.02),
        "ece_quantile": _ci(ece_q, 0.02),
        "mce_uniform": ece_u + 0.06,
        "rmsce_uniform": ece_u + 0.02,
        "spiegelhalter": {
            "z_stat": spieg_z,
            "p_value": spieg_p,
            "is_degenerate": False,
        },
        "murphy_uniform": {
            "brier_score": brier,
            "reliability": rel,
            "resolution": res,
            "uncertainty": unc,
            "within_bin_residual": round(brier - (rel - res + unc), 6),
            "n_non_empty_bins": 10,
            "strategy": "uniform",
        },
        "murphy_exact": {
            "brier_score": brier,
            "reliability": rel + 0.03,
            "resolution": res + 0.03,
            "uncertainty": unc,
            "within_bin_residual": 0.0,
            "n_non_empty_bins": min(n_obs, 90),
            "strategy": "exact",
        },
        "logit_flb": glm_obj,
        "n_bins": 10,
        "note": None,
    }


def _uniform_bins(counts: list[int], total_n: int) -> dict[str, Any]:
    bins: list[dict[str, Any]] = []
    for idx, cnt in enumerate(counts):
        lo = idx / 10.0
        hi = (idx + 1) / 10.0
        mid = (lo + hi) / 2.0
        gap = -0.02 if idx >= 6 else 0.01
        bins.append(
            {
                "bin_index": idx,
                "lower_edge": lo,
                "upper_edge": hi,
                "count": cnt,
                "weight": cnt / total_n,
                "mean_pred": mid,
                "empirical_freq": max(0.0, min(1.0, mid + gap)),
                "signed_gap": gap,
                "abs_gap": abs(gap),
                "std_err": 0.05,
            }
        )
    return {"bins": bins}


def _synthetic_audit_payload() -> dict[str, Any]:
    guards = {
        "hist_bid_ask_dropped": True,
        "no_leakage_columns": True,
        "buffer_ge_2h": True,
        "tau_days_gt_0": True,
        "vol_usd_ge_1000": True,
        "p_mkt_in_001_099": True,
        "outcome_y_binary": True,
        "zero_duplicates": True,
        "single_venue_only": True,
    }
    return {
        "schema_version": "eda_audit_strata_v1",
        "venues": {
            "polymarket": {
                "venue": "polymarket",
                "guards": guards,
                "date_range": {
                    "snapshot_ts_min_utc": "2026-04-01T00:00:00+00:00",
                    "snapshot_ts_max_utc": "2026-11-30T00:00:00+00:00",
                    "end_time_min_utc": "2026-06-01T00:00:00+00:00",
                    "end_time_max_utc": "2026-12-05T00:00:00+00:00",
                },
                "overall": _coverage_entry(200, 160, "ok", truncated_pct=23.5),
                "volume_tertile_cutoffs_usd": {
                    "min": 1234.56,
                    "q33": 5500.0,
                    "median": 9876.54,
                    "q67": 21000.0,
                    "max": 456789.12,
                },
                "coverage": {
                    "canonical_category": {
                        "politics": _coverage_entry(140, 110, "ok", truncated_pct=25.0),
                        "sports": _coverage_entry(35, 28, "ok", truncated_pct=14.3),
                        "crypto": _coverage_entry(9, 7, "insufficient", truncated_pct=22.2),
                        "tech": _coverage_entry(16, 8, "insufficient", truncated_pct=12.5),
                    },
                    "canonical_category_collapsed": {
                        "politics": _coverage_entry(140, 110, "ok", truncated_pct=25.0),
                        "sports": _coverage_entry(35, 28, "ok", truncated_pct=14.3),
                        "other_categories": _coverage_entry(
                            25, 15, "low_power", truncated_pct=16.0
                        ),
                    },
                    "vol_tier": {
                        "low_vol": _coverage_entry(67, 58, "ok", truncated_pct=10.4),
                        "mid_vol": _coverage_entry(66, 55, "ok", truncated_pct=18.2),
                        "high_vol": _coverage_entry(67, 52, "ok", truncated_pct=41.8),
                    },
                    "tau_bucket": {
                        "<1d": _coverage_entry(50, 45, "ok", truncated_pct=32.0),
                        "1-3d": _coverage_entry(40, 36, "ok", truncated_pct=20.0),
                        "3-7d": _coverage_entry(35, 32, "ok", truncated_pct=20.0),
                        "7-30d": _coverage_entry(40, 38, "ok", truncated_pct=15.0),
                        ">30d": _coverage_entry(35, 33, "ok", truncated_pct=8.6),
                    },
                    "yes_no_flag": {
                        "yes_no": _coverage_entry(198, 158, "ok", truncated_pct=23.7),
                        "symmetric_non_yes_no": _coverage_entry(2, 2, "insufficient"),
                    },
                },
                "confounding": {
                    "spearman": {
                        "vol_usd_le_t_vs_tau_days": {"n": 200, "rho": -0.4321, "p_value": 0.0002},
                        "vol_usd_le_t_vs_abs_p_minus_05": {
                            "n": 200,
                            "rho": -0.2111,
                            "p_value": 0.0027,
                        },
                        "tau_days_vs_abs_p_minus_05": {
                            "n": 200,
                            "rho": -0.1555,
                            "p_value": 0.0278,
                        },
                    },
                    "crosstab_category_x_vol_tier": {
                        "politics": {"low_vol": 45, "mid_vol": 48, "high_vol": 47},
                        "sports": {"low_vol": 12, "mid_vol": 10, "high_vol": 13},
                        "crypto": {"low_vol": 5, "mid_vol": 2, "high_vol": 2},
                        "tech": {"low_vol": 5, "mid_vol": 6, "high_vol": 5},
                    },
                    "crosstab_category_x_tau_bucket_collapsed": {
                        "politics": {"<1d": 35, "1-3d": 28, "3-7d": 25, ">=7d": 52},
                        "sports": {"<1d": 10, "1-3d": 7, "3-7d": 6, ">=7d": 12},
                        "crypto": {"<1d": 2, "1-3d": 2, "3-7d": 1, ">=7d": 4},
                        "tech": {"<1d": 3, "1-3d": 3, "3-7d": 3, ">=7d": 7},
                    },
                },
            },
            "kalshi": {
                "venue": "kalshi",
                "guards": guards,
                "date_range": {
                    "snapshot_ts_min_utc": "2026-05-01T00:00:00+00:00",
                    "snapshot_ts_max_utc": "2026-12-01T00:00:00+00:00",
                    "end_time_min_utc": "2026-06-10T00:00:00+00:00",
                    "end_time_max_utc": "2026-12-06T00:00:00+00:00",
                },
                "overall": _coverage_entry(240, 175, "ok", truncated_pct=0.0),
                "volume_tertile_cutoffs_usd": {
                    "min": 1050.0,
                    "q33": 3800.0,
                    "median": 7500.0,
                    "q67": 16500.0,
                    "max": 999999.0,
                },
                "coverage": {
                    "canonical_category": {
                        "economics": _coverage_entry(80, 19, "low_power"),
                        "finance": _coverage_entry(10, 8, "insufficient"),
                        "sports": _coverage_entry(100, 92, "ok"),
                        "weather": _coverage_entry(50, 48, "ok"),
                    },
                    "canonical_category_collapsed": {
                        "economics": _coverage_entry(80, 19, "low_power"),
                        "other_categories": _coverage_entry(10, 8, "insufficient"),
                        "sports": _coverage_entry(100, 92, "ok"),
                        "weather": _coverage_entry(50, 48, "ok"),
                    },
                    "vol_tier": {
                        "low_vol": _coverage_entry(80, 72, "ok"),
                        "mid_vol": _coverage_entry(80, 55, "ok"),
                        "high_vol": _coverage_entry(80, 62, "ok"),
                    },
                    "tau_bucket": {
                        "<1d": _coverage_entry(90, 82, "ok"),
                        "1-3d": _coverage_entry(80, 68, "ok"),
                        "3-7d": _coverage_entry(40, 31, "ok"),
                        "7-30d": _coverage_entry(20, 15, "low_power"),
                        ">30d": _coverage_entry(10, 7, "insufficient"),
                    },
                    "yes_no_flag": {
                        "yes_no": _coverage_entry(240, 175, "ok"),
                        "symmetric_non_yes_no": _coverage_entry(0, 0, "insufficient"),
                    },
                },
                "confounding": {
                    "spearman": {
                        "vol_usd_le_t_vs_tau_days": {"n": 240, "rho": -0.0412, "p_value": 0.525},
                        "vol_usd_le_t_vs_abs_p_minus_05": {
                            "n": 240,
                            "rho": -0.0185,
                            "p_value": 0.775,
                        },
                        "tau_days_vs_abs_p_minus_05": {
                            "n": 240,
                            "rho": 0.0642,
                            "p_value": 0.322,
                        },
                    },
                    "crosstab_category_x_vol_tier": {
                        "economics": {"low_vol": 15, "mid_vol": 35, "high_vol": 30},
                        "finance": {"low_vol": 7, "mid_vol": 3, "high_vol": 0},
                        "sports": {"low_vol": 20, "mid_vol": 32, "high_vol": 48},
                        "weather": {"low_vol": 38, "mid_vol": 10, "high_vol": 2},
                    },
                    "crosstab_category_x_tau_bucket_collapsed": {
                        "economics": {"<1d": 20, "1-3d": 20, "3-7d": 18, ">=7d": 22},
                        "finance": {"<1d": 6, "1-3d": 2, "3-7d": 0, ">=7d": 2},
                        "sports": {"<1d": 40, "1-3d": 32, "3-7d": 22, ">=7d": 6},
                        "weather": {"<1d": 24, "1-3d": 26, "3-7d": 0, ">=7d": 0},
                    },
                },
            },
        },
    }


def _synthetic_metrics_payload() -> dict[str, Any]:
    poly_overall = _stratum(
        200,
        160,
        "ok",
        bias=-0.0042,
        brier=0.0612,
        ll=0.2134,
        ece_u=0.0411,
        ece_q=0.0315,
        alpha=0.0415,
        p_alpha=0.8123,
        beta=1.3456,
        p_beta=0.0612,
        spieg_z=-1.876,
        spieg_p=0.0606,
        rel=0.0052,
        res=0.1844,
        unc=0.2408,
        bss=0.7458,
    )
    poly_overall["reliability_uniform"] = _uniform_bins([80, 12, 8, 6, 4, 4, 6, 10, 10, 60], 200)
    poly_overall["reliability_quantile"] = poly_overall["reliability_uniform"]

    kal_overall = _stratum(
        240,
        175,
        "ok",
        bias=-0.0345,
        brier=0.2198,
        ll=0.6211,
        ece_u=0.0744,
        ece_q=0.0712,
        alpha=-0.1412,
        p_alpha=0.4112,
        beta=0.6123,
        p_beta=0.0021,
        spieg_z=3.412,
        spieg_p=0.0006,
        rel=0.0114,
        res=0.0416,
        unc=0.2499,
        bss=0.1204,
    )
    kal_overall["reliability_uniform"] = _uniform_bins(
        [10, 18, 22, 32, 42, 34, 28, 22, 12, 20], 240
    )
    kal_overall["reliability_quantile"] = kal_overall["reliability_uniform"]

    poly_tail_nonpol = _stratum(5, 5, "insufficient", bias=0.21)
    poly_tail_nonpol["tail_weight"] = 0.25
    poly_tail_nonpol["signed_bias_contribution"] = 0.0525
    poly_tail_nonpol["signed_bias_share"] = 0.85

    poly_tail_pol = _stratum(15, 15, "low_power", bias=0.012, beta=None)
    poly_tail_pol["tail_weight"] = 0.75
    poly_tail_pol["signed_bias_contribution"] = 0.009
    poly_tail_pol["signed_bias_share"] = 0.15

    kal_tail_econ = _stratum(
        28, 11, "low_power", bias=-0.275, beta=None, spieg_z=3.5, spieg_p=0.0005
    )
    kal_tail_econ["tail_weight"] = 0.4516
    kal_tail_econ["signed_bias_contribution"] = -0.1242
    kal_tail_econ["signed_bias_share"] = 0.5812

    kal_tail_sprt = _stratum(26, 26, "ok", bias=-0.125, beta=None, spieg_z=1.9, spieg_p=0.057)
    kal_tail_sprt["tail_weight"] = 0.4194
    kal_tail_sprt["signed_bias_contribution"] = -0.0524
    kal_tail_sprt["signed_bias_share"] = 0.2812

    kal_tail_wthr = _stratum(8, 8, "insufficient", bias=-0.22)
    kal_tail_wthr["tail_weight"] = 0.129
    kal_tail_wthr["signed_bias_contribution"] = -0.0284
    kal_tail_wthr["signed_bias_share"] = 0.1376

    return {
        "schema_version": "eda_flb_stratified_v1",
        "parameters": {
            "seed": 42,
            "n_resamples": 200,
            "glm_min_clusters": 20,
            "glm_clip_eps": 1e-6,
            "exploratory_in_sample": True,
        },
        "venues": {
            "polymarket": {
                "venue": "polymarket",
                "venue_overall": poly_overall,
                "by_category": {
                    "politics": _stratum(140, 110, "ok", brier=0.0555, beta=1.3111),
                    "sports": _stratum(35, 28, "ok", brier=0.0911, beta=1.9222),
                    "other_categories": _stratum(25, 15, "low_power", brier=0.0688, beta=None),
                    "crypto": _stratum(9, 7, "insufficient", bias=-0.03),
                    "tech": _stratum(16, 8, "insufficient", bias=0.09),
                },
                "by_volume_tier": {
                    "low_vol": _stratum(67, 58, "ok", beta=3.2100, p_beta=0.0211),
                    "mid_vol": _stratum(66, 55, "ok", beta=1.0411, p_beta=0.8122),
                    "high_vol": _stratum(67, 52, "ok", beta=1.2411, p_beta=0.3511),
                    "sensitivity_excluding_truncated": {
                        "n_excluded": 47,
                        "excluded_pct": 23.5,
                        "excluded_by_original_tier": {"low_vol": 7, "mid_vol": 12, "high_vol": 28},
                        "overall": _stratum(153, 130, "ok", beta=1.2211),
                        "by_original_tier": {
                            "low_vol": _stratum(60, 52, "ok", beta=3.1800, p_beta=0.0244),
                            "mid_vol": _stratum(54, 49, "ok", beta=1.0100, p_beta=0.9500),
                            "high_vol": _stratum(39, 36, "ok", beta=1.0500, p_beta=0.8100),
                        },
                        "by_recomputed_tertile": {
                            "low_vol": _stratum(51, 46, "ok", beta=3.0900, p_beta=0.0299),
                            "mid_vol": _stratum(51, 47, "ok", beta=1.0300, p_beta=0.8900),
                            "high_vol": _stratum(51, 45, "ok", beta=1.0600, p_beta=0.7900),
                        },
                    },
                },
                "by_contract_type": {
                    "is_yes_no_audit": {
                        "yes_no": _stratum(198, 158, "ok", beta=1.3311),
                        "symmetric_non_yes_no": _stratum(2, 2, "insufficient", bias=0.11),
                    },
                    "neg_risk_audit_counts": {"true": 168, "false": 32, "null": 0},
                    "structural_subclass": {
                        "neg_risk_bracket": _stratum(168, 134, "ok", beta=1.3511),
                        "standalone_binary": _stratum(32, 26, "ok", beta=1.4111),
                    },
                },
                "by_tau_bucket": {
                    "<1d": _stratum(50, 45, "ok", beta=1.0911, p_beta=0.7100),
                    "1-3d": _stratum(40, 36, "ok", beta=1.2511, p_beta=0.4100),
                    "3-7d": _stratum(35, 32, "ok", beta=1.3111, p_beta=0.3300),
                    "7-30d": _stratum(40, 38, "ok", beta=1.1811, p_beta=0.4200),
                    ">30d": _stratum(35, 33, "ok", beta=3.8811, p_beta=0.0411),
                },
                "probability_zones": {
                    "longshot_yes": _stratum(92, 82, "ok", bias=-0.017, beta=None),
                    "mid_low": _stratum(22, 20, "low_power", bias=-0.06, beta=None),
                    "mid_high": _stratum(16, 16, "low_power", bias=0.09, beta=None),
                    "favorite_yes": _stratum(70, 68, "ok", bias=0.014, beta=None),
                },
                "specular_flb_check": {
                    "gap_longshot": -0.017,
                    "gap_favorite": 0.014,
                    "gap_sum_longshot_plus_favorite": -0.003,
                    "gap_sum_ci95": _ci(-0.003, 0.03),
                    "gap_diff_favorite_minus_longshot": 0.031,
                    "gap_diff_ci95": _ci(0.031, 0.04),
                    "longshot_power_status": "ok",
                    "favorite_power_status": "ok",
                    "symmetry_diagnosis": "consistent_with_yes_no_symmetry",
                    "note": None,
                },
                "tail_driver_check": {
                    "interval": "[0.60, 0.90)",
                    "overall": _stratum(20, 20, "low_power", bias=0.055, beta=None),
                    "by_macro_category": {
                        "non_politics": poly_tail_nonpol,
                        "politics": poly_tail_pol,
                    },
                    "primary_driver": "non_politics",
                    "primary_driver_summary": {
                        "macro_category": "non_politics",
                        "N": 5,
                        "G": 5,
                        "cluster_ratio": 1.0,
                        "power_status": "insufficient",
                        "signed_bias": 0.21,
                        "signed_bias_contribution": 0.0525,
                        "signed_bias_share": 0.85,
                        "tail_weight": 0.25,
                    },
                },
            },
            "kalshi": {
                "venue": "kalshi",
                "venue_overall": kal_overall,
                "by_category": {
                    "economics": _stratum(80, 19, "low_power", bias=-0.055, ece_u=0.131, beta=None),
                    "finance": _stratum(10, 8, "insufficient", bias=0.04),
                    "sports": _stratum(100, 92, "ok", brier=0.2444, bss=0.02, beta=0.5311),
                    "weather": _stratum(50, 48, "ok", brier=0.2055, bss=0.16, beta=0.7711),
                },
                "by_volume_tier": {
                    "low_vol": _stratum(80, 72, "ok", beta=0.9511, p_beta=0.8400),
                    "mid_vol": _stratum(80, 55, "ok", beta=0.6311, p_beta=0.0082),
                    "high_vol": _stratum(80, 62, "ok", beta=0.5511, p_beta=0.0091),
                    "sensitivity_excluding_truncated": {
                        "n_excluded": 0,
                        "excluded_pct": 0.0,
                        "note": "No truncated trade histories on Kalshi",
                    },
                },
                "by_contract_type": {
                    "is_yes_no_audit": {
                        "yes_no": _stratum(240, 175, "ok", beta=0.6123, p_beta=0.0021),
                        "symmetric_non_yes_no": _stratum(0, 0, "insufficient", bias=None),
                    },
                    "structural_subclass": {
                        "sports_head_to_head": _stratum(99, 91, "ok", bss=0.019, beta=0.5211),
                        "threshold_or_bracket": _stratum(141, 84, "ok", bss=0.215, beta=0.7111),
                    },
                },
                "by_tau_bucket": {
                    "<1d": _stratum(90, 82, "ok", beta=0.6411, p_beta=0.0211),
                    "1-3d": _stratum(80, 68, "ok", beta=0.5711, p_beta=0.0077),
                    "3-7d": _stratum(40, 31, "ok", beta=0.7511, p_beta=0.2700),
                    "7-30d": _stratum(20, 15, "low_power", beta=None),
                    ">30d": _stratum(10, 7, "insufficient", bias=0.15),
                    ">=7d": _stratum(30, 21, "ok", beta=0.8511, p_beta=0.5200),
                },
                "probability_zones": {
                    "longshot_yes": _stratum(28, 22, "low_power", bias=0.035, beta=None),
                    "mid_low": _stratum(96, 86, "ok", bias=0.031, beta=None),
                    "mid_high": _stratum(84, 72, "ok", bias=-0.121, beta=None),
                    "favorite_yes": _stratum(32, 24, "ok", bias=-0.061, beta=None),
                },
                "specular_flb_check": {
                    "gap_longshot": 0.035,
                    "gap_favorite": -0.061,
                    "gap_sum_longshot_plus_favorite": -0.026,
                    "gap_sum_ci95": _ci(-0.026, 0.12),
                    "gap_diff_favorite_minus_longshot": -0.096,
                    "gap_diff_ci95": _ci(-0.096, 0.14),
                    "longshot_power_status": "low_power",
                    "favorite_power_status": "ok",
                    "symmetry_diagnosis": "consistent_with_yes_no_symmetry",
                    "note": None,
                },
                "tail_driver_check": {
                    "interval": "[0.60, 0.90)",
                    "overall": _stratum(
                        62, 48, "ok", bias=-0.205, beta=None, spieg_z=4.11, spieg_p=0.00004
                    ),
                    "by_macro_category": {
                        "economics": kal_tail_econ,
                        "sports": kal_tail_sprt,
                        "weather": kal_tail_wthr,
                    },
                    "primary_driver": "economics",
                    "primary_driver_summary": {
                        "macro_category": "economics",
                        "N": 28,
                        "G": 11,
                        "cluster_ratio": 2.545455,
                        "power_status": "low_power",
                        "signed_bias": -0.275,
                        "signed_bias_contribution": -0.1242,
                        "signed_bias_share": 0.5812,
                        "tail_weight": 0.4516,
                    },
                },
            },
        },
    }


def _populate_figures(figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name in _MODULE.EXPECTED_FIGURES:
        (figures_dir / name).write_bytes(PNG_STUB)


def test_generate_report_renders_all_sections_and_json_values_dynamically(tmp_path: Path) -> None:
    """Report renders all 5 sections, links all 4 figures, and interpolates JSON numbers."""
    audit_path = tmp_path / "audit.json"
    metrics_path = tmp_path / "metrics.json"
    figures_dir = tmp_path / "reports" / "figures"
    out_path = tmp_path / "reports" / "01_calibration_eda.md"

    audit_path.write_text(json.dumps(_synthetic_audit_payload()), encoding="utf-8")
    metrics_path.write_text(json.dumps(_synthetic_metrics_payload()), encoding="utf-8")
    _populate_figures(figures_dir)

    exit_code = _MODULE.main(
        [
            "--audit-json",
            str(audit_path),
            "--metrics-json",
            str(metrics_path),
            "--figures-dir",
            str(figures_dir),
            "--out",
            str(out_path),
        ]
    )
    assert exit_code == 0
    assert out_path.exists()

    # Atomic write leaves no stray temporary files
    leftovers = [p for p in out_path.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []

    text = out_path.read_text(encoding="utf-8")

    # All 5 mandatory sections + 4 stratified subsections present
    for heading in (
        "## 1. Executive Summary & Dataset Integrity Audit",
        "## 2. Polymarket vs. Kalshi — Calibration vs. Sharpness Decomposition",
        "## 3. Stratified Empirical Analysis (4 Dimensions)",
        "### 3(a). Canonical Category",
        "### 3(b). Point-in-Time Volume Tertiles & Truncation Sensitivity",
        "### 3(c). Contract Type, Structural Subclass & Tail YES/NO Asymmetry",
        "### 3(d). Time-to-Resolution (`tau`)",
        "## 4. Statistical Sanity & Confounding Audit",
        "## 5. Concrete Design Implications for Weeks 7–9 Modeling",
    ):
        assert heading in text

    # All 4 figures linked via relative paths from reports/01_calibration_eda.md
    for fig_name in _MODULE.EXPECTED_FIGURES:
        assert f"(figures/{fig_name})" in text

    # Sentinel values unique to the synthetic JSON must appear (zero hardcoded numbers)
    for sentinel in (
        "0.0612",  # Polymarket Brier
        "1.3456",  # Polymarket beta
        "0.2198",  # Kalshi Brier
        "0.6123",  # Kalshi beta
        "23.5%",  # Polymarket truncated_pct
        "G=19",  # Kalshi economics cluster count
        "-0.4321",  # Polymarket Spearman rho
        "58.1%",  # Kalshi economics share of [0.60, 0.90) bias
        "$1,234.56",  # Polymarket min volume cutoff
        "3.8811",  # Polymarket >30d beta
    ):
        assert sentinel in text

    # Deterministic byte-for-byte output on repeat invocation
    out_path_2 = tmp_path / "reports" / "01_calibration_eda_copy.md"
    _MODULE.generate_eda_report(
        audit_json=audit_path,
        metrics_json=metrics_path,
        figures_dir=figures_dir,
        out_path=out_path_2,
    )
    assert out_path.read_text(encoding="utf-8") == out_path_2.read_text(encoding="utf-8")


def test_validation_rejects_bad_schema_and_missing_figures(tmp_path: Path) -> None:
    """Builder fails loudly on schema mismatch or missing PNG figures."""
    audit_payload = _synthetic_audit_payload()
    metrics_payload = _synthetic_metrics_payload()
    figures_dir = tmp_path / "figures"
    _populate_figures(figures_dir)
    out_path = tmp_path / "out.md"

    bad_audit = dict(audit_payload, schema_version="wrong_v0")
    with pytest.raises(ValueError, match="Unexpected audit schema_version"):
        _MODULE.build_eda_report_markdown(
            bad_audit, metrics_payload, figures_dir=figures_dir, out_path=out_path
        )

    bad_metrics = dict(metrics_payload, schema_version="wrong_v0")
    with pytest.raises(ValueError, match="Unexpected metrics schema_version"):
        _MODULE.build_eda_report_markdown(
            audit_payload, bad_metrics, figures_dir=figures_dir, out_path=out_path
        )

    (figures_dir / _MODULE.FIG04_NAME).unlink()
    with pytest.raises(FileNotFoundError, match=_MODULE.FIG04_NAME):
        _MODULE.build_eda_report_markdown(
            audit_payload, metrics_payload, figures_dir=figures_dir, out_path=out_path
        )


def test_missing_json_artifact_raises_file_not_found(tmp_path: Path) -> None:
    """Missing JSON input raises FileNotFoundError before creating output."""
    figures_dir = tmp_path / "figures"
    _populate_figures(figures_dir)
    out_path = tmp_path / "report.md"

    with pytest.raises(FileNotFoundError):
        _MODULE.generate_eda_report(
            audit_json=tmp_path / "does_not_exist.json",
            metrics_json=tmp_path / "also_missing.json",
            figures_dir=figures_dir,
            out_path=out_path,
        )
    assert not out_path.exists()


def test_report_prose_spearman_sign_and_collapsed_categories_regression(tmp_path: Path) -> None:
    """Regression: tau vs |p-0.5| < 0 prose sign is accurate and collapsed list matches N < 15."""
    audit = _synthetic_audit_payload()
    metrics = _synthetic_metrics_payload()
    # Explicitly supply pooled_categories = ["crypto"] (tech has N=16 >= 15, only G=8 insufficient)
    metrics["venues"]["polymarket"]["by_category"]["other_categories"]["pooled_categories"] = [
        "crypto"
    ]
    figures_dir = tmp_path / "figures"
    _populate_figures(figures_dir)

    md = _MODULE.build_eda_report_markdown(
        audit,
        metrics,
        figures_dir=figures_dir,
        out_path=tmp_path / "report.md",
    )
    assert "longer-horizon snapshots contain more extreme prices" not in md
    assert "longer-horizon snapshots also sit closer to `0.50`" in md
    assert "`1` sparse categories (`crypto`) collapsed into `other_categories`" in md


def test_report_handles_none_shares_separated_glms_and_none_spearman(tmp_path: Path) -> None:
    """Regression: None signed_bias_share, separated GLM dicts, and None Spearman never crash."""
    audit = _synthetic_audit_payload()
    metrics = _synthetic_metrics_payload()
    figures_dir = tmp_path / "figures"
    _populate_figures(figures_dir)

    # Set Kalshi Spearman pairs to None (constant input edge case)
    for pair in audit["venues"]["kalshi"]["confounding"]["spearman"].values():
        pair["rho"] = None
        pair["p_value"] = None

    # Set Kalshi tail signed_bias_share to None (zero overall bias edge case)
    ks_td = metrics["venues"]["kalshi"]["tail_driver_check"]
    ks_td["primary_driver_summary"]["signed_bias_share"] = None
    for macro in ks_td["by_macro_category"].values():
        macro["signed_bias_share"] = None

    # Set all Polymarket short/med tau GLMs to separated dicts (beta=None, alpha=None)
    separated_glm = {
        "alpha": None,
        "alpha_se": None,
        "alpha_ci95": None,
        "p_alpha_eq_0": None,
        "beta": None,
        "beta_se": None,
        "beta_ci95": None,
        "wald_z_beta_eq_1": None,
        "p_beta_eq_1": None,
        "n_obs": 40,
        "n_clusters": 35,
        "converged": False,
        "separation_detected": True,
        "exploratory_in_sample": True,
        "note": "Suppressed: complete or quasi-complete separation detected",
    }
    for bucket in ("<1d", "1-3d", "3-7d", "7-30d"):
        metrics["venues"]["polymarket"]["by_tau_bucket"][bucket]["logit_flb"] = dict(separated_glm)

    md = _MODULE.build_eda_report_markdown(
        audit,
        metrics,
        figures_dir=figures_dir,
        out_path=tmp_path / "report.md",
    )
    assert "## 5. Concrete Design Implications for Weeks 7–9 Modeling" in md
    assert "`max |ρ| = —`, all `p >= —`" in md
    assert "`β` ranging from `—` to `—`" in md
