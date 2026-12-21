# ASR-Keyword-boosting - common task runner
# Run `make help` for a list of targets.

PYTHON := .venv/bin/python
PIP    := .venv/bin/pip

.PHONY: help venv test test-fast smoke smoke-real train-frozen train-unfrozen lint format dev-deps clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

venv: ## Create .venv and install pinned deps
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

test: ## Run the full pytest suite (273 tests across 19 files)
	$(PYTHON) -m pytest tests/ -v

test-fast: ## Run only tests not marked slow/gpu/integration
	$(PYTHON) -m pytest tests/ -v -m "not slow and not gpu and not integration"

smoke: ## Synthetic smoke test (requires cached HF encoder weights)
	bash ./scripts/utils/smoke_test.sh

smoke-real: ## Smoke test with one real LibriSpeech batch
	bash ./scripts/utils/smoke_real_batch.sh

train-frozen: ## Frozen training (projection heads only)
	bash ./scripts/local/train_frozen.sh

train-unfrozen: ## Unfrozen training (encoder finetuning)
	bash ./scripts/local/train_unfrozen.sh

lint: ## Check code style with ruff (run `make dev-deps` first)
	$(PYTHON) -m ruff check src/ tests/

format: ## Auto-format and auto-fix with ruff
	$(PYTHON) -m ruff format src/ tests/
	$(PYTHON) -m ruff check src/ tests/ --fix

dev-deps: ## Install dev dependencies (ruff, pre-commit)
	$(PIP) install ruff pre-commit
	pre-commit install || echo "pre-commit not on PATH - run '$(PIP) install pre-commit' then 'pre-commit install'"

clean: ## Remove __pycache__, .pytest_cache, .ruff_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -prune -exec rm -rf {} +
