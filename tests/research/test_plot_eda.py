"""Offline unit tests for research/03_plot_eda.py."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np

from pm_quant.ingest.historical_schema import (
    HistoricalSnapshotRecord,
    write_historical_parquet,
)
from pm_quant.ingest.schemas import Venue

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SCRIPT_PATH = _REPO_ROOT / "research" / "03_plot_eda.py"
_SPEC = importlib.util.spec_from_file_location("research_03_plot_eda", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules["research_03_plot_eda"] = _MODULE
_SPEC.loader.exec_module(_MODULE)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_record(
    *,
    venue: Venue,
    market_id: str,
    event_id: str,
    category: str,
    is_yes_no: bool,
    neg_risk: bool | None,
    tau_hours: float,
    p_mkt: float,
    vol_usd_le_t: float,
    outcome_y: Literal[0, 1],
    trades_truncated: bool = False,
) -> HistoricalSnapshotRecord:
    end_ts = datetime(2026, 10, 15, 12, 0, 0, tzinfo=UTC)
    snap_ts = end_ts - timedelta(hours=tau_hours)
    tau_dec = Decimal(f"{tau_hours / 24.0:.6f}")
    return HistoricalSnapshotRecord(
        venue=venue,
        market_id=market_id,
        token_id=f"tok_{market_id}" if venue == "polymarket" else None,
        event_id=event_id,
        title=f"Synthetic {market_id}",
        category=category,
        outcome_side="yes" if is_yes_no else "outcome_0",
        outcome_label="Yes" if is_yes_no else "Team A",
        is_yes_no=is_yes_no,
        neg_risk=neg_risk,
        open_time_utc=snap_ts - timedelta(days=5),
        snapshot_ts_utc=snap_ts,
        end_time_utc=end_ts,
        tau_days=tau_dec,
        log1p_tau=math.log1p(float(tau_dec)),
        p_mkt=Decimal(f"{p_mkt:.6f}"),
        vol_usd_le_t=Decimal(f"{vol_usd_le_t:.2f}"),
        vol_contracts_le_t=Decimal("2000.00") if venue == "kalshi" else None,
        vol_unit="usd" if venue == "polymarket" else "contracts_notional",
        trade_count_le_t=20,
        trades_truncated=trades_truncated,
        price_source="candlestick" if venue == "kalshi" else "clob_midpoint",
        outcome_y=outcome_y,
        fee_type=None,
        hist_yes_bid=Decimal(f"{max(0.01, p_mkt - 0.01):.6f}"),
        hist_yes_ask=Decimal(f"{min(0.99, p_mkt + 0.01):.6f}"),
    )


def _write_synthetic_venue(data_dir: Path, venue: Venue, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    records: list[HistoricalSnapshotRecord] = []
    tau_choices = [6.0, 36.0, 120.0, 240.0, 900.0]

    if venue == "polymarket":
        categories = ["politics"] * 45 + ["sports"] * 25 + ["culture"] * 10
    else:
        categories = ["KXNFLGAME"] * 35 + ["KXCPI"] * 25 + ["KXHIGHNY"] * 20

    for idx, cat in enumerate(categories):
        p_val = float(np.clip(rng.uniform(0.03, 0.97), 0.01, 0.99))
        y_val: Literal[0, 1] = 1 if int(rng.binomial(1, p_val)) == 1 else 0
        records.append(
            _make_record(
                venue=venue,
                market_id=f"{venue}_{idx:04d}",
                event_id=f"{venue}_evt_{idx % 40:04d}",
                category=cat,
                is_yes_no=(idx > 0) if venue == "polymarket" else True,
                neg_risk=(idx % 3 != 0) if venue == "polymarket" else None,
                tau_hours=tau_choices[idx % len(tau_choices)],
                p_mkt=p_val,
                vol_usd_le_t=float(rng.uniform(1200.0, 15000.0)),
                outcome_y=y_val,
                trades_truncated=(venue == "polymarket" and idx % 5 == 0),
            )
        )

    out_path = data_dir / f"{venue}_v1.parquet"
    write_historical_parquet(records, out_path)
    return out_path


def _ci(est: float, half: float = 0.04) -> dict[str, float]:
    return {
        "estimate": est,
        "ci_low": est - half,
        "ci_high": est + half,
    }


def _stratum(
    *,
    n_obs: int,
    n_clusters: int,
    status: str,
    bias: float | None = -0.02,
    ece_q: float | None = 0.05,
    beta: float | None = 1.1,
) -> dict[str, Any]:
    if status == "insufficient":
        return {
            "N": n_obs,
            "G": n_clusters,
            "power_status": "insufficient",
            "signed_bias": bias,
            "signed_bias_ci95": None,
            "ece_quantile": None,
            "brier": None,
            "logit_flb": None,
            "murphy_uniform": None,
        }
    return {
        "N": n_obs,
        "G": n_clusters,
        "power_status": status,
        "signed_bias": bias,
        "signed_bias_ci95": _ci(bias, 0.05) if bias is not None else None,
        "ece_quantile": _ci(ece_q, 0.03) if ece_q is not None else None,
        "brier": _ci(0.15, 0.02),
        "logit_flb": (
            {"alpha": 0.02, "beta": beta} if (beta is not None and n_clusters >= 20) else None
        ),
        "murphy_uniform": {"resolution": 0.12, "uncertainty": 0.24},
    }


def _write_minimal_metrics_json(path: Path) -> Path:
    payload: dict[str, Any] = {
        "schema_version": "eda_flb_stratified_v1",
        "venues": {
            "polymarket": {
                "venue_overall": _stratum(
                    n_obs=80, n_clusters=40, status="ok", bias=-0.01, ece_q=0.04, beta=1.25
                ),
                "by_category": {
                    "politics": _stratum(
                        n_obs=45, n_clusters=30, status="ok", bias=-0.01, beta=1.30
                    ),
                    "sports": _stratum(n_obs=25, n_clusters=18, status="low_power", bias=0.02),
                    "other_categories": _stratum(
                        n_obs=35, n_clusters=25, status="ok", bias=0.03, beta=1.15
                    ),
                    "culture": _stratum(n_obs=10, n_clusters=5, status="insufficient", bias=-0.04),
                },
                "by_contract_type": {
                    "is_yes_no_audit": {
                        "yes_no": _stratum(n_obs=78, n_clusters=39, status="ok"),
                        "symmetric_non_yes_no": _stratum(
                            n_obs=2, n_clusters=2, status="insufficient", bias=0.10
                        ),
                    },
                    "structural_subclass": {
                        "neg_risk_bracket": _stratum(
                            n_obs=55, n_clusters=32, status="ok", bias=-0.01, beta=1.28
                        ),
                        "standalone_binary": _stratum(
                            n_obs=25, n_clusters=18, status="low_power", bias=0.02
                        ),
                    },
                },
                "by_volume_tier": {
                    "low_vol": _stratum(
                        n_obs=27, n_clusters=22, status="ok", bias=0.01, ece_q=0.04
                    ),
                    "mid_vol": _stratum(
                        n_obs=27, n_clusters=22, status="ok", bias=0.02, ece_q=0.05
                    ),
                    "high_vol": _stratum(
                        n_obs=26, n_clusters=21, status="ok", bias=-0.03, ece_q=0.06
                    ),
                    "sensitivity_excluding_truncated": {
                        "excluded_pct": 18.75,
                        "excluded_by_original_tier": {"low_vol": 3, "mid_vol": 4, "high_vol": 8},
                    },
                },
                "by_tau_bucket": {
                    "<1d": _stratum(n_obs=16, n_clusters=15, status="low_power", bias=-0.02),
                    "1-3d": _stratum(n_obs=16, n_clusters=15, status="low_power", bias=-0.01),
                    "3-7d": _stratum(n_obs=16, n_clusters=15, status="low_power", bias=0.02),
                    "7-30d": _stratum(n_obs=16, n_clusters=15, status="low_power", bias=0.01),
                    ">30d": _stratum(n_obs=16, n_clusters=15, status="low_power", bias=-0.01),
                },
                "probability_zones": {
                    "longshot_yes": _stratum(n_obs=25, n_clusters=20, status="ok", bias=-0.02),
                    "mid_low": _stratum(n_obs=20, n_clusters=18, status="low_power", bias=-0.04),
                    "mid_high": _stratum(n_obs=15, n_clusters=14, status="low_power", bias=0.05),
                    "favorite_yes": _stratum(
                        n_obs=20, n_clusters=18, status="low_power", bias=0.02
                    ),
                },
            },
            "kalshi": {
                "venue_overall": _stratum(
                    n_obs=80, n_clusters=40, status="ok", bias=-0.03, ece_q=0.07, beta=0.70
                ),
                "by_category": {
                    "sports": _stratum(n_obs=35, n_clusters=30, status="ok", bias=-0.02, beta=0.55),
                    "weather": _stratum(
                        n_obs=30, n_clusters=24, status="ok", bias=-0.01, beta=0.76
                    ),
                    "economics": _stratum(n_obs=35, n_clusters=17, status="low_power", bias=-0.06),
                    "finance": _stratum(n_obs=10, n_clusters=8, status="insufficient", bias=0.03),
                },
                "by_contract_type": {
                    "is_yes_no_audit": {
                        "yes_no": _stratum(n_obs=80, n_clusters=40, status="ok"),
                        "symmetric_non_yes_no": _stratum(
                            n_obs=0, n_clusters=0, status="insufficient", bias=None
                        ),
                    },
                    "structural_subclass": {
                        "sports_head_to_head": _stratum(
                            n_obs=35, n_clusters=30, status="ok", bias=-0.02, beta=0.52
                        ),
                        "threshold_or_bracket": _stratum(
                            n_obs=45, n_clusters=25, status="ok", bias=-0.04, beta=0.74
                        ),
                    },
                },
                "by_volume_tier": {
                    "low_vol": _stratum(
                        n_obs=27, n_clusters=22, status="ok", bias=0.01, ece_q=0.06
                    ),
                    "mid_vol": _stratum(
                        n_obs=27, n_clusters=22, status="ok", bias=-0.08, ece_q=0.09
                    ),
                    "high_vol": _stratum(
                        n_obs=26, n_clusters=21, status="ok", bias=-0.02, ece_q=0.07
                    ),
                    "sensitivity_excluding_truncated": {
                        "excluded_pct": 0.0,
                    },
                },
                "by_tau_bucket": {
                    "<1d": _stratum(n_obs=30, n_clusters=25, status="ok", bias=-0.03, ece_q=0.06),
                    "1-3d": _stratum(n_obs=30, n_clusters=24, status="ok", bias=-0.05, ece_q=0.10),
                    "3-7d": _stratum(n_obs=25, n_clusters=18, status="low_power", bias=0.02),
                    "7-30d": _stratum(n_obs=20, n_clusters=16, status="low_power", bias=-0.12),
                    ">30d": _stratum(n_obs=10, n_clusters=8, status="insufficient", bias=0.15),
                },
                "probability_zones": {
                    "longshot_yes": _stratum(
                        n_obs=20, n_clusters=18, status="low_power", bias=0.03
                    ),
                    "mid_low": _stratum(n_obs=25, n_clusters=22, status="ok", bias=0.04),
                    "mid_high": _stratum(n_obs=25, n_clusters=22, status="ok", bias=-0.11),
                    "favorite_yes": _stratum(
                        n_obs=10, n_clusters=8, status="insufficient", bias=-0.06
                    ),
                },
            },
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_plot_eda_generates_four_valid_pngs_offline(tmp_path: Path) -> None:
    """Offline end-to-end test verifying all 4 PNGs with low_power & insufficient strata."""
    assert matplotlib.get_backend().lower() == "agg"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_synthetic_venue(data_dir, "polymarket", seed=101)
    _write_synthetic_venue(data_dir, "kalshi", seed=202)

    metrics_path = _write_minimal_metrics_json(tmp_path / "metrics.json")
    out_dir = tmp_path / "figures"

    rc = _MODULE.main(
        [
            "--data-dir",
            str(data_dir),
            "--metrics-json",
            str(metrics_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    generated = sorted(p.name for p in out_dir.glob("*.png"))
    assert generated == sorted(_MODULE.EXPECTED_FIGURES)

    for filename in _MODULE.EXPECTED_FIGURES:
        png_path = out_dir / filename
        assert png_path.exists(), f"Missing expected PNG: {filename}"
        raw = png_path.read_bytes()
        assert len(raw) > 1000, f"PNG {filename} too small ({len(raw)} bytes)"
        assert raw[:8] == PNG_MAGIC, f"Invalid PNG magic bytes in {filename}"


def test_plot_eda_is_byte_deterministic_and_inherits_metrics_bootstrap_params(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Two runs produce identical PNG bytes and inherit seed/n_resamples from metrics JSON."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_synthetic_venue(data_dir, "polymarket", seed=101)
    _write_synthetic_venue(data_dir, "kalshi", seed=202)

    metrics_path = _write_minimal_metrics_json(tmp_path / "metrics.json")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload["parameters"] = {"seed": 7, "n_resamples": 120}
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    _MODULE.generate_all_eda_figures(
        data_dir=data_dir,
        metrics_json=metrics_path,
        out_dir=out_a,
    )
    _MODULE.generate_all_eda_figures(
        data_dir=data_dir,
        metrics_json=metrics_path,
        out_dir=out_b,
    )

    for filename in _MODULE.EXPECTED_FIGURES:
        assert (out_a / filename).read_bytes() == (out_b / filename).read_bytes()

    # Figure 1 legend explicitly clarifies i.i.d. binomial CI
    fig1_src = Path(_SCRIPT_PATH).read_text(encoding="utf-8")
    assert "95% i.i.d. binom. CI" in fig1_src

    # Verify metrics parameters propagate to plot_fig04_tail_asymmetry_yes_no
    captured: dict[str, int] = {}
    orig_fig4 = _MODULE.plot_fig04_tail_asymmetry_yes_no

    def _spy_fig4(*args: Any, **kwargs: Any) -> Any:
        captured["seed"] = kwargs["seed"]
        captured["n_resamples"] = kwargs["n_resamples"]
        return orig_fig4(*args, **kwargs)

    monkeypatch.setattr(_MODULE, "plot_fig04_tail_asymmetry_yes_no", _spy_fig4)
    _MODULE.generate_all_eda_figures(
        data_dir=data_dir,
        metrics_json=metrics_path,
        out_dir=tmp_path / "run_spy",
    )

    assert captured == {"seed": 7, "n_resamples": 120}
