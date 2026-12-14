# pm-quant — Prediction Market Calibration & Execution

[![CI](https://github.com/nicoferro17/prediction-market-calibration/actions/workflows/ci.yml/badge.svg)](https://github.com/nicoferro17/prediction-market-calibration/actions/workflows/ci.yml)

`pm-quant` is a quantitative research framework for binary prediction markets (**Polymarket** and **Kalshi**), built end-to-end on public APIs and open-source tooling.
It separates true statistical miscalibration from microstructure friction by pairing hierarchical Bayesian probability estimation with empirical L2 orderbook execution modeling.
Every historical backtest applies counterfactual November 2026 taker fees and strict anti-leakage controls to evaluate realistic, uncertainty-adjusted net alpha.

## Research Architecture (Two Pillars)

1. **Hierarchical Bayesian Calibration (`models/`, `evaluation/`)**
   Models systematic probability miscalibration across venues, market categories, liquidity tiers, and time-to-resolution with full posterior uncertainty, benchmarked against frequentist baselines using proper scoring rules and reliability diagnostics.
2. **Taker L2 Execution & Bayesian Kelly (`ingest/`, `execution/`, `backtest/`)**
   Reconstructs normalized L2 orderbook depth (exact `Decimal` pricing, spread, slippage, and counterfactual taker fees) and sizes positions via posterior-uncertainty-aware Bayesian Kelly allocation under walk-forward historical backtesting.

## Repository Layout

```text
src/pm_quant/
  ingest/      # Async venue API clients (Kalshi v2, Polymarket Gamma/CLOB/Data v2) & schemas
  evaluation/  # Proper scoring rules, reliability curves, calibration diagnostics
  models/      # Frequentist baselines and hierarchical Bayesian calibration models
  execution/   # L2 orderbook slippage, counterfactual taker fees, Bayesian Kelly sizing
  backtest/    # Walk-forward and event-driven historical backtesting
  live/        # Monitoring, paper trading, and operational workflows
research/      # Reproducible EDA pipeline scripts (01..04) & shared Pillar 1 utilities
reports/       # Generated calibration reports, JSON EDA artifacts, and PNG figures
docs/          # Live API verification notes & 2026 fee schedules
tests/         # Offline unit tests (default) & opt-in live API integration tests (-m live)
```

## Daily L2 Snapshot Collector

An automated GitHub Actions pipeline ([`daily_pipeline.yml`](.github/workflows/daily_pipeline.yml)) collects normalized dual-side (`yes`/`no`) L2 orderbook snapshots from Polymarket and Kalshi every day at **`17 15 * * *` UTC** (15:17 UTC) and publishes them to the public Hugging Face Dataset: [Nicoferro17/prediction-market-calibration](https://huggingface.co/datasets/Nicoferro17/prediction-market-calibration).

- **Universe selection policy (`ingest/universe.py`)**: deterministic per-venue selection with separate budgets for `target_series` (weather, macro/economics, and weekly recurring series within a **45-day** resolution horizon) and `volume_core` (highest-24h-volume active markets), explicitly excluding Kalshi MVE/combo tickers (`KXMVE*`/`KXMULTI*`) and 5m/15m crypto markets.
- **Versioned Parquet schema (`ingest/storage.py`)**: Zstd-compressed daily files (`l2_snapshots/YYYY-MM-DD.parquet`) written with explicit `L2_SNAPSHOT_SCHEMA_V1` (`schema_version = 'v1'`), exact `Decimal` prices/sizes capped at top-20 depth per side (`bid_prices` desc, `ask_prices` asc), explicit `volume_24h_unit` (`usd` on Polymarket, `contracts` on Kalshi), and DuckDB `read_parquet(..., union_by_name=true)` verification (`scripts/verify_l2_snapshot.py`).

## Historical Point-in-Time Backfill

A finite-perimeter, resumable historical backfill pipeline (`scripts/run_backfill.py`) constructs leakage-free calibration datasets published as versioned Zstd Parquets (`historical/polymarket_v1.parquet` and `historical/kalshi_v1.parquet`) on Hugging Face Datasets under `HISTORICAL_CALIBRATION_SCHEMA_V1`.

- **Stratified finite perimeter (`ingest/historical_schema.py`)**: deterministic SHA-256 candidate selection (`BackfillPerimeter`) balanced across category × month windows while excluding Kalshi MVE/combo tickers (`KXMVE*`/`KXMULTI*`) and 5m/15m short-term crypto markets.
- **Point-in-time venue ingestion (`ingest/backfill_polymarket.py`, `ingest/backfill_kalshi.py`)**: Polymarket uses chronological Gamma pagination (`limit=100`, never lifetime-volume ordering), Data API v2 prices with CLOB `/prices-history` fallback, and `/v2/trades` (`condition=` batches, `taker_only=true`, cursor pagination); Kalshi routes seamlessly across `/historical/cutoff` (`> cutoff` live `/markets` vs `< cutoff` `/historical/markets` + candlesticks) with `0.16s` monotonic request pacing.
- **Four pure anti-leakage guards (`ingest/backfill_guards.py`)**: enforces point-in-time activity `vol_usd_le_t >= $1,000` across both venues (taker USD trades on Polymarket; contract-notional USD `sum(contracts * p)` alongside `vol_contracts_le_t` on Kalshi) strictly `<= t_i` (zero Gamma final-volume usage), midpoint bounds `p_mkt` in `[0.01, 0.99]`, anti-oracle delay (`tau` measured against `endDate`/`close_time` with a 2h pre-resolution buffer, never delayed `settlement_ts`), and strict deduplication to 1 snapshot row per `(venue, market_id)` across variable `tau` buckets including `tau < 1d`.
- **Verification & sync (`scripts/verify_historical_backfill.py`, `ingest/hf_sync.py`)**: runs JSONL-checkpointed execution gated by 8 DuckDB SQL invariants (`read_parquet(..., union_by_name=true)`) prior to idempotent Hugging Face upload.

## Calibration Evaluation & Experiment Tracking

The probabilistic evaluation engine (`src/pm_quant/evaluation/`) implements strictly proper scoring rules, calibration diagnostics, cluster-aware inference, and cumulative experiment logging:

- **Proper scoring rules & KL ↔ Kelly bridge (`evaluation/scoring.py`)**: Brier Score, Brier Skill Score (BSS), exact Murphy (1973) decomposition (`REL - RES + UNC + WBR` for continuous binned forecasts; `WBR = 0` on `strategy='exact'`), natural-log (nats) Log-Loss with symmetric `eps=1e-15` clipping, binary entropy `H(p)`, Bernoulli KL-divergence `D_KL(p* || p_mkt)`, and explicit frictionless Kelly growth rate verifying `Delta_G_Kelly == D_KL`.
- **Reliability diagnostics & global test (`evaluation/calibration.py`)**: uniform and quantile reliability curves sharing exact binning with Murphy (`RMSCE^2 == REL`), ECE/MCE/RMSCE, and the Spiegelhalter (1986) two-sided z-test with safe handling of degenerate zero-variance cases (`Var_0 <= 1e-30`).
- **Event-level cluster-bootstrap (`evaluation/bootstrap.py`)**: deterministic (`np.random.default_rng`) univariate and paired cluster-bootstrap grouped by normalized `event_id` (mapping missing/blank `event_id` rows to unique singleton keys so independent markets never collapse), exposed via `evaluate_calibration()`.
- **DSR experiment log & baseline CLI (`evaluation/experiments.py`, `scripts/evaluate_baseline.py`)**: immutable 26-column `experiments_log.csv` with atomic writes, schema-drift and duplicate-ID guards, and `count_dsr_trials()` separating `stage='baseline'` benchmarks from modeling/backtest trials for the Week 13 Deflated Sharpe Ratio.

## Quickstart

Requires Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install core + dev dependencies (ruff, mypy, pytest, pytest-cov, matplotlib)
uv sync --dev

# Run lint, format check, strict mypy, and offline unit test suite
make check

# Optional: run live API integration tests against public Kalshi & Polymarket endpoints
uv run pytest -m live -q
```

## Documentation

- [2026 API Verification & Counterfactual Taker Fee Schedule](docs/api_and_fees_2026.md) — Live endpoint schema checks, Polymarket CLOB vs. Data API v2 comparison, and November 2026 taker fee formulas for Polymarket International and Kalshi.
- [Week 4 Baseline Calibration & Reliability Report](reports/week4_baseline_reliability.md) — Separate Polymarket (`N=320`) and Kalshi (`N=350`) raw market-midpoint baseline metrics with event-level cluster-bootstrap 95% CIs and uniform/quantile reliability tables.
- [Week 5 Empirical Calibration & FLB EDA Report](reports/01_calibration_eda.md) — Reproducible (`make eda`) single-venue integrity audit, Murphy calibration vs. sharpness decomposition, 4-dimension stratified FLB & tail YES/NO symmetry analysis, confounding audit, and Weeks 7–9 hierarchical modeling implications.
