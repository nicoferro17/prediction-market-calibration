.PHONY: install lint format typecheck test collect backfill-dry eda check

install:
	uv sync --dev

lint:
	uv run ruff check src tests scripts research

format:
	uv run ruff format --check src tests scripts research

typecheck:
	uv run mypy src tests scripts research

test:
	uv run pytest -q

collect:
	uv run python scripts/collect_daily.py --dry-run

backfill-dry:
	uv run python scripts/run_backfill.py --venue all --months 6 --max-markets-per-venue 20 --concurrency 3 --dry-run

eda:
	uv run python research/01_audit_and_strata.py --download-hf
	uv run python research/02_flb_stratified.py --download-hf
	uv run python research/03_plot_eda.py --download-hf
	uv run python research/04_build_report.py

check: lint format typecheck test
