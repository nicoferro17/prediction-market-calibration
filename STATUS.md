# Project Status

## Done
- Week 1 (week-1-done): Initialized `pm-quant` repo and CI (`ruff`, `mypy --strict`, `pytest`), verified live Polymarket/Kalshi APIs and documented Nov 2026 counterfactual taker fees (`docs/api_and_fees_2026.md`), built immutable schemas (`schemas.py`), `AsyncRateLimitedClient` (`http.py`), `KalshiClient` (`kalshi.py`), `PolymarketClient` (`polymarket.py`), offline unit suites (68 tests, 92% coverage on `pm_quant.ingest`), opt-in live integration tests (`tests/ingest/test_live_integration.py`, `@pytest.mark.live`), and portfolio `README.md`.
- Week 2 (week-2-done): Built deterministic L2 universe selector (`universe.py`, separate target-series/core budgets, 45d horizon, MVE & 5m/15m crypto exclusions), versioned Zstd Parquet storage (`storage.py`, `L2_SNAPSHOT_SCHEMA_V1`, top-20 depth cap, explicit `snapshot_date`, DuckDB `union_by_name=true`), async daily collector (`collector.py`, exact Kalshi weather series expansion, `scripts/collect_daily.py`), idempotent HF Datasets sync (`hf_sync.py`), scheduled GitHub Actions workflow (`daily_pipeline.yml`, cron `17 15 * * *` UTC, DuckDB verify before HF upload), hardened 6-invariant verifier (`scripts/verify_l2_snapshot.py`, PASS on first live HF snapshot `2026-11-23.parquet`), and README/brief docs (192 tests, 94% coverage on `pm_quant.ingest`).
- Week 3 (week-3-done): Built stratified point-in-time historical backfill (`historical_schema.py`, `HISTORICAL_CALIBRATION_SCHEMA_V1`, `parse_gamma_market()` untouched, `backfill_polymarket.py` with `limit=100` Gamma slicing, Data v2 -> CLOB fallback incl. 404 skip, & `/v2/trades` `taker_only=true` temporally batched with solo truncation fallback, `backfill_kalshi.py` with `/historical/cutoff` routing & `0.16s` semaphore-scoped monotonic pacing in `http.py`/`kalshi.py`, JSONL checkpoints), 4 pure anti-leakage guards (`backfill_guards.py` incl. `settlement_ts` bans), idempotent HF historical sync (`hf_sync.py`), `scripts/run_backfill.py` (cross-venue gated HF upload) + 8-invariant DuckDB verifier (`scripts/verify_historical_backfill.py` incl. 2h buffer & `tau` consistency), and `README.md` docs; verified 6-month live backfill (`670` clean rows, 0 HTTP 429s: `320` Polymarket incl. `78` `<1d` / `24.4%`, `350` Kalshi incl. `131` `<1d` / `37.4%`, `8/8` DuckDB PASS; `265` tests, `93%` coverage on `pm_quant.ingest`).
- Week 4 Block 1: Implemented strict input validation (`evaluation/types.py`, Polars `Decimal(12,6)`/`UInt8` -> `float64`), shared `_assign_bins()`, `MurphyDecomposition`, Brier Score, BSS, and exact Murphy decomposition with explicit WBR (`evaluation/scoring.py`) + 39 offline tests (`tests/evaluation/test_brier_murphy.py`; `304` total passing).
- Week 4 Block 2: Extended `evaluation/scoring.py` & `types.py` with natural-log Log-Loss (`DEFAULT_LOG_LOSS_EPS=1e-15`, symmetric clipping), `binary_entropy`, `kl_divergence_bernoulli`, `frictionless_kelly_growth_rate`, and `kl_kelly_bridge` (`KLKellyBridgeResult`) + 16 offline tests (`tests/evaluation/test_log_loss_kl_bridge.py`; `320` total passing).

## In Progress
- None.

## Next Atomic Task
- Week 4 Block 3: Implement `evaluation/calibration.py` (`reliability_curve`, ECE/MCE/RMSCE, `spiegelhalter_z_test`) and dataclasses in `types.py`.

## Known Issues
- None.
