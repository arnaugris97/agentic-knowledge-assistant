.PHONY: help install test test-unit test-integration test-e2e lint format clean run

# Default target
help:
	@echo "Available commands:"
	@echo "  make install       Install dependencies"
	@echo "  make run           Run the API server"
	@echo "  make test          Run all tests"
	@echo "  make test-unit     Run unit tests only"
	@echo "  make test-integration  Run integration tests only"
	@echo "  make test-e2e      Run E2E tests (requires OPENAI_API_KEY)"
	@echo "  make clean         Clean generated files"

# Installation
install:
	pip install -r requirements.txt

# Run server
run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Testing
test:
	pytest tests/ -v

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

test-e2e:
	@echo "Note: E2E tests require OPENAI_API_KEY environment variable"
	pytest tests/e2e/ -v

# Cleanup
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage
	rm -rf .mypy_cache
	rm -rf .ruff_cache
