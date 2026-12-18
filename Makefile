PYTHON ?= python

.PHONY: install-dev lint typecheck test-unit verify-local verify-local-cpu verify-local-all clean

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src scripts tests

typecheck:
	$(PYTHON) -m mypy src scripts

test-unit:
	$(PYTHON) -m pytest tests/unit

verify-local:
	$(PYTHON) -m scripts.verify_local --stage unit

verify-local-cpu:
	$(PYTHON) -m scripts.verify_local --stage unit --stage pipeline

verify-local-all:
	$(PYTHON) -m scripts.verify_local --all

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache src/*.egg-info build dist