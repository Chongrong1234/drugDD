.PHONY: install install-dev test bench train artifacts clean

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip
PYTEST ?= $(PYTHON) -m pytest

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev]"

test:
	$(PYTEST)

bench:
	$(PYTHON) -m lamdiff.cli.benchmark_speed

train:
	$(PYTHON) -m lamdiff.cli.train --config-dir configs --quick-epochs 2

artifacts:
	$(PYTHON) -m lamdiff.cli.generate_artifacts

clean:
	rm -rf build dist src/*.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
