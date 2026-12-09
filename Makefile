.PHONY: help install lint test test-all check demo validate build clean

help:
	@echo "Targets:"
	@echo "  install   Create .venv and install the project with dev extras"
	@echo "  lint      Run ruff check"
	@echo "  test      Run the default offline suite (excludes integration/gpu)"
	@echo "  test-all  Run all tests including marked integration/gpu (requires prerequisites)"
	@echo "  check     Run lint and the default offline test suite"
	@echo "  demo      Run the offline synthetic demo"
	@echo "  validate  Validate the example configuration"
	@echo "  build     Build wheel and sdist with uv"
	@echo "  clean     Remove build/test caches (keeps .venv)"

install:
	test -d .venv || uv venv
	uv pip install -e '.[dev]'

lint:
	uv run ruff check .

test:
	uv run pytest -m "not integration and not gpu" -q

test-all:
	uv run pytest -q

check: lint test

demo:
	uv run inference-diagnostics demo

validate:
	uv run inference-diagnostics validate --config examples/config.example.yaml

build:
	uv build

clean:
	rm -rf build dist .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete