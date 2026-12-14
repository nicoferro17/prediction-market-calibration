"""Offline unit and end-to-end tests for research/01_audit_and_strata.py."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from pm_quant.ingest.historical_schema import (
    HistoricalSnapshotRecord,
    write_historical_parquet,
)
from pm_quant.ingest.schemas import Venue

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SCRIPT_PATH = _REPO_ROOT / "research" / "01_audit_and_strata.py"
_SPEC = importlib.util.spec_from_file_location("research_01_audit_and_strata", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules["research_01_audit_and_strata"] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _make_record(
    *,
    venue: Venue,
    market_id: str,
    event_id: str | None,
    category: str | None,
    fee_type: str | None = None,
    is_yes_no: bool = True,
    neg_risk: bool | None = None,
    tau_hours: float = 48.0,
    p_mkt: float = 0.55,
    vol_usd_le_t: float = 2500.0,
    outcome_y: Any = 1,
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
        fee_type=fee_type,
        hist_yes_bid=Decimal(f"{max(0.01, p_mkt - 0.01):.6f}"),
        hist_yes_ask=Decimal(f"{min(0.99, p_mkt + 0.01):.6f}"),
    )


def _write_synthetic_venue(data_dir: Path, venue: Venue, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    tau_choices = [6.0, 36.0, 120.0, 240.0, 900.0]
    if venue == "polymarket":
        # 20 politics, 12 tech (N < 15 -> collapsed into other_categories), 4 crypto
        categories = ["politics"] * 20 + ["tech"] * 12 + ["crypto"] * 4
    else:
        # 20 sports, 16 economics, 8 finance (N < 15 -> collapsed into other_categories)
        categories = ["KXNFLGAME"] * 20 + ["KXCPI"] * 16 + ["KXINX"] * 8

    records: list[HistoricalSnapshotRecord] = []
    for idx, cat in enumerate(categories):
        p_val = float(np.clip(0.08 + 0.84 * (idx / max(1, len(categories) - 1)), 0.01, 0.99))
        y_val = int(rng.binomial(1, p_val))
        records.append(
            _make_record(
                venue=venue,
                market_id=f"{venue}_mkt_{idx:03d}",
                event_id=f"{venue}_evt_{idx // 2:03d}",
                category=None if venue == "polymarket" else cat,
                fee_type=f"{cat}_fees" if venue == "polymarket" else None,
                is_yes_no=(idx != 0) if venue == "polymarket" else True,
                neg_risk=(idx % 2 == 0) if venue == "polymarket" else None,
                tau_hours=tau_choices[idx % len(tau_choices)],
                p_mkt=p_val,
                vol_usd_le_t=float(1200.0 + idx * 350.0),
                outcome_y=y_val,
                trades_truncated=(venue == "polymarket" and idx % 4 == 0),
            )
        )
    out_path = data_dir / f"{venue}_v1.parquet"
    return write_historical_parquet(records, out_path)


def test_spearman_pair_handles_constant_and_short_arrays() -> None:
    short = _MODULE._spearman_pair(np.array([1.0, 2.0]), np.array([2.0, 3.0]))
    assert short == {"n": 2, "rho": None, "p_value": None}

    const = _MODULE._spearman_pair(np.array([5.0, 5.0, 5.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert const == {"n": 4, "rho": None, "p_value": None}

    monotone = _MODULE._spearman_pair(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
    )
    assert monotone["n"] == 5
    assert monotone["rho"] == pytest.approx(1.0)
    assert monotone["p_value"] == pytest.approx(0.0)


def test_summarize_stratum_handles_empty_frame() -> None:
    empty = pl.DataFrame(
        schema={
            "cluster_id": pl.String,
            "outcome_y": pl.UInt8,
            "p_mkt": pl.Float64,
            "trades_truncated": pl.Boolean,
        }
    )
    summary = _MODULE._summarize_stratum(empty)
    assert summary["n_obs"] == 0
    assert summary["n_clusters"] == 0
    assert summary["power"]["status"] == "insufficient"
    assert summary["o_bar"] == 0.0
    assert summary["p_bar"] == 0.0
    assert summary["truncated_pct"] == 0.0


def test_audit_and_strata_cli_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "historical"
    _write_synthetic_venue(data_dir, "polymarket", seed=11)
    _write_synthetic_venue(data_dir, "kalshi", seed=22)
    out_path = tmp_path / "reports" / "01_audit_strata.json"

    rc = _MODULE.main(
        [
            "--data-dir",
            str(data_dir),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    assert [p for p in out_path.parent.iterdir() if p.name.endswith(".tmp")] == []

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "eda_audit_strata_v1"
    assert set(payload["venues"].keys()) == {"polymarket", "kalshi"}

    pm = payload["venues"]["polymarket"]
    ks = payload["venues"]["kalshi"]
    assert all(pm["guards"].values())
    assert all(ks["guards"].values())
    assert len(pm["guards"]) == 9
    assert pm["overall"]["n_obs"] == 36
    assert ks["overall"]["n_obs"] == 44

    # Categories with N < 15 (tech=12, crypto=4) collapse into other_categories (N=16)
    pm_coll = pm["coverage"]["canonical_category_collapsed"]
    assert pm_coll["politics"]["n_obs"] == 20
    assert pm_coll["other_categories"]["n_obs"] == 16
    assert "tech" not in pm_coll
    assert "crypto" not in pm_coll

    # Cross-tab row totals match total N
    pm_ct_vol = pm["confounding"]["crosstab_category_x_vol_tier"]
    assert sum(sum(row.values()) for row in pm_ct_vol.values()) == 36
    ks_ct_tau = ks["confounding"]["crosstab_category_x_tau_bucket_collapsed"]
    assert sum(sum(row.values()) for row in ks_ct_tau.values()) == 44

    # Volume tertiles are monotonic
    for rep in (pm, ks):
        vc = rep["volume_tertile_cutoffs_usd"]
        assert vc["min"] <= vc["q33"] <= vc["median"] <= vc["q67"] <= vc["max"]
