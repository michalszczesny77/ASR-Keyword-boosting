# AGENTS.md

## What is this repo?

ASR-Keyword-boosting is a public snapshot of a **closed, archival research project** on keyword retrieval for contextual ASR biasing.

The system has two parts:

1. **GLCLAP retriever:** Data2Vec2-large (audio) + mBERT (text) contrastive model with 512-d projection heads and a global + local symmetric InfoNCE loss. It retrieves candidate keywords for an audio segment.
2. **Keyword-biasing evaluation:** the retrieved Top-K keywords are injected as Whisper-large-v3's `initial_prompt` on Earnings-22 and scored with WER, K-WER, U-WER, keyword recall/precision, and paired bootstrap tests.

Status: **archived / closed**. Do not assume active maintenance or bundled experiment artifacts.

## Verified metrics

- Tests: 273 pytest tests across 19 files.
- LibriSpeech retrieval (hard protocol): frozen AUC 0.870 / F1 0.421; unfrozen DDP AUC 0.998 / F1 0.907.
- Final rare-KL (801 words, keyword-bearing subset n=9,078): oracle K-WER -4.87pp; glclap K-WER -2.75pp (p < 1e-4), WER -0.38pp (p = 0.018), 31.9% of the oracle WER gain; retrieval R 20.1% / P 13.6% / F1 14.9%; OOV recall 16.4% -> 30.0% with oracle.
- Raw checkpoints, datasets, and evaluation JSON/JSONL files are not included in this repository. Numbers are reported from the original runs.

## Map

- `src/glclap/` - model, frozen/unfrozen/DDP training, retrieval, alignment, evaluation.
- `src/keyword_biasing/` - Earnings-22 loader, keyword extraction, Whisper backend, prompt builder, metrics, bootstrap, aggregation.
- `configs/` - YAML configs. Base configs are local; hardware configs use `${VAR}` placeholders.
- `scripts/slurm/` - SLURM templates using environment variables (`PROJECT_ROOT`, `DATA_ROOT`, `OUTPUT_ROOT`, `CHECKPOINT_DIR`, `LOG_DIR`, `LIBS_ROOT`, `CONTAINER_IMAGE`, `BIND_MOUNT`).
- `scripts/local/` - local training wrappers.
- `scripts/utils/` - smoke checks, validator, watchdog.
- `tests/` - 273 tests across 19 files; heavy deps may skip some tests.
- `docs/` - results, docs index, glossary, methodology template, ADRs, architecture diagram, paper links.
- `notebooks/` - analysis and demo notebooks; they expect `outputs/` from original runs.
- `analysis_scripts/` - aggregation and diagnostics for Earnings-22 runs.

## Run tests and smoke checks

```bash
make venv
make test
make lint
make smoke
```

`make smoke` runs with offline flags and requires the base encoder weights in the local Hugging Face cache. Extra keyword-biasing dependencies live in `requirements_keyword_biasing.txt`.

Full training/eval entry points:

```bash
python -m src.glclap.training.main_frozen --config configs/glclap/base/frozen_base_mvp.yaml
python -m src.glclap.training.main_unfrozen --config configs/glclap/base/unfrozen_base_mvp.yaml
python -m src.glclap.inference.eval_retrieval --help
```

## Working rules

- **English only** in code, comments, docs, and commit messages. Use plain ASCII hyphens, not typographic dashes.
- **Zero private data:** never commit credentials, `.env` files, private paths, personal emails, datasets, checkpoints, or private company/client names.
- **Keep results honest:** cite only verified numbers from `docs/eval-results.md` and the experiment docs; state limitations (retriever precision 13.6%, soft-prompt OOV ceiling ~30%, small full-corpus WER change) when summarizing results.
- **Respect path placeholders:** hardware configs and SLURM scripts are templates. Do not replace `${DATA_ROOT}` / `${OUTPUT_ROOT}` / `${CHECKPOINT_DIR}` placeholders with machine-specific absolute paths.
- **Preserve scope boundaries:** `src/glclap/` must not import from `src/keyword_biasing/`; `src/keyword_biasing/` may import from `src/glclap/` and `src/common/`.
- **No bundled artifacts:** `outputs/`, checkpoints, datasets, and `eval_results/` are gitignored. Notebooks are historical analysis records.
