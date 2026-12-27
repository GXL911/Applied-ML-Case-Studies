.PHONY: help install install-all audit lint test clean

help:
	@echo "install      Install core project dependencies"
	@echo "install-all  Install core, optional model, research, and dev dependencies"
	@echo "audit        Create a metadata-only manifest from local raw CSV files"
	@echo "lint         Run Ruff"
	@echo "test         Run pytest"
	@echo "clean        Remove local Python cache/build artifacts"

install:
	python -m pip install -e .

install-all:
	python -m pip install -e ".[models,research,dev]"

audit:
	python -m hcdr.data_audit --data-dir data/raw/original --output data/manifest.local.yaml

lint:
	ruff check .

test:
	pytest

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	rm -rf .ruff_cache .coverage htmlcov build dist *.egg-info
