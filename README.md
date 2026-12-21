# ASR Keyword Boosting

GLCLAP-style contrastive keyword retriever (Data2Vec2-large audio + mBERT text) that selects per-segment keywords and injects them as an `initial_prompt` into Whisper-large-v3.

**Archived research project.** This repository is a public snapshot of a closed research project on audio-conditioned keyword retrieval for contextual ASR biasing. Raw checkpoints, datasets, and raw evaluation outputs are not included.

![Architecture](docs/architecture.svg)

## Headline results

### 1. GLCLAP retriever on LibriSpeech test-clean (hard protocol)

Protocol: 5 positive + 95 negative keywords, same-speaker negatives, 614 samples of at least 10 seconds, stop words filtered, minimum word length 3.

| Model | AUC-ROC | Best F1 | Score gap |
|---|---|---|---|
| Frozen v1 (projection heads only) | 0.870 | 0.421 | 0.055 |
| Unfrozen DDP v1 (encoder finetuning) | 0.998 | 0.907 | 0.200 |

Encoder finetuning is essential: the frozen projection-only model barely separates same-speaker keywords, while the unfrozen DDP model reaches near-perfect AUC and production-viable F1.

### 2. Keyword biasing on Earnings-22 with Whisper-large-v3 (final rare-KL run)

Setup: Whisper-large-v3 via faster-whisper, Earnings-22 chunked into 57,391 segments, 801-word rare keyword list (zipf < 3.0 including OOV, case preserved, surface matching), random K=10, keyword-bearing subset n=9,078 (15.8%), paired bootstrap with 1,000 iterations. The GLCLAP retriever is trained on GigaSpeech-L (~2,500 h) with both encoders unfrozen.

| Method | WER (kw-bearing) | K-WER | U-WER | Recall@KW | Precision@KW | OOV Recall |
|---|---|---|---|---|---|---|
| `no_prompt` | 30.56% | 57.38% | 27.87% | 56.4% | 94.0% | 16.4% |
| `oracle` (perfect-retrieval ceiling) | 29.36% | 52.52% | 27.22% | 61.2% | 94.1% | 30.0% |
| `glclap` (trained retriever) | 30.18% | 54.66% | 27.85% | 56.7% | 84.0% | 19.1% |
| `random` (K=10 control) | 34.38% | 56.74% | 32.08% | 53.0% | 44.0% | 16.6% |

Paired deltas versus `no_prompt` (keyword-bearing subset):

- `oracle`: K-WER -4.87pp (p < 1e-4), WER -1.20pp (p < 1e-4), OOV recall 16.4% -> 30.0%.
- `glclap`: K-WER -2.75pp (p < 1e-4), WER -0.38pp (p = 0.018), recovering **31.9%** of the oracle WER gain.
- `random`: WER +3.83pp (p < 1e-4), confirming that gains come from keyword correctness rather than prompt format.
- Retrieval quality of `glclap` against oracle keywords: Recall 20.1%, Precision 13.6%, F1 14.9%.

A previous baseline with a 2,277-word common keyword list and no anti-hallucination guards produced a null `glclap` result (-0.015pp WER, p = 0.89, 1.8% of the oracle ceiling); the rare-KL rebuild and local frame-level retrieval head reversed that result. See [`docs/eval-results.md`](docs/eval-results.md) for the full tables and the v1/v2 baseline.

## Limitations and honest takeaways

- **Low retriever precision on the real rare keyword list:** Precision 13.6% and Recall 20.1% against oracle keywords. The retriever adds useful signal, but most retrieved candidates are wrong.
- **Soft-prompt OOV ceiling:** Even with oracle keywords, Whisper OOV recall reaches only 30.0%. An `initial_prompt` is a soft hint, not hard keyword injection.
- **Small overall WER effect:** Rare words are rare (15.8% of segments). Full-set WER movement is below 0.5pp; on the full set `glclap` is +0.04pp (not significant). K-WER and keyword-bearing WER are the decision-relevant metrics.
- **Reported, not bundled, artifacts:** Checkpoints, datasets, and raw JSONL/JSON evaluation outputs are not in this repository, so the numbers above are reported results rather than one-command reproducible artifacts.

## How it works

1. **Audio branch:** a 16 kHz audio segment is encoded by Data2Vec2-large (`facebook/data2vec-audio-large`).
2. **Text branch:** candidate keywords are encoded by mBERT (`bert-base-multilingual-uncased`).
3. **Contrastive space:** both encoders feed 512-dimensional projection heads with a learnable temperature and a symmetric global + local InfoNCE loss. The local head scores each keyword against audio frames (max-over-time cosine), which is used for keyword retrieval.
4. **Biasing:** top-K keywords above the retrieval threshold are packed into Whisper's `initial_prompt` under its BPE token budget; Whisper-large-v3 then transcribes the segment.

Key design choices are recorded in [`docs/architecture-decisions/`](docs/architecture-decisions/).

## Repository layout

```text
src/glclap/             GLCLAP model, training (frozen/unfrozen/DDP), retrieval, eval
src/keyword_biasing/    Earnings-22 pipeline, Whisper backend, metrics, bootstrap
src/common/             Shared config loader
configs/                YAML configs (base and hardware placeholder configs)
scripts/                Local helpers, SLURM templates, smoke checks, utilities
tests/                  273 pytest tests across 19 files
docs/                   Results, glossary, ADRs, references, architecture diagram
notebooks/              Demo, evaluation, and rare-KL results notebooks
analysis_scripts/       Aggregation and diagnostic scripts for Earnings-22 runs
```

## Quick Start

```bash
# Create a virtual environment and install the core dependencies
make venv

# Run the test suite (273 tests across 19 files)
make test

# Run the synthetic smoke test (requires cached Hugging Face encoder weights)
make smoke

# Lint and format checks (install dev tools with: make dev-deps)
make lint

# Optional extra dependencies for the keyword-biasing pipeline
.venv/bin/pip install -r requirements_keyword_biasing.txt
```

Notes:

- Hardware configs under `configs/glclap/hardware/` and `configs/keyword_biasing/` use readable `${VAR}` placeholders such as `${DATA_ROOT}`, `${OUTPUT_ROOT}`, `${CHECKPOINT_DIR}`, `${MODEL_ROOT}`, and `${PROJECT_ROOT}`. Copy a config and resolve those placeholders for your environment before running.
- `make smoke` expects the base encoder weights in the local Hugging Face cache because the smoke wrapper runs with offline flags; remove the offline variables or pre-download the weights on a networked machine if needed.
- Full training and evaluation require LibriSpeech, GigaSpeech-L, and Earnings-22 plus trained checkpoints. Those artifacts are not included in this repository.
- Notebooks expect run outputs under `outputs/` (gitignored) and are kept as analysis records, not as zero-data demos.

## Documentation

| Document | Purpose |
|---|---|
| [`docs/README.md`](docs/README.md) | Documentation index |
| [`docs/eval-results.md`](docs/eval-results.md) | Consolidated metrics tables (retrieval + keyword biasing) |
| [`docs/experiments/baseline_results.md`](docs/experiments/baseline_results.md) | Earnings-22 keyword-biasing baseline (v1, v2, rare-KL) |
| [`docs/experiments/glclap_retriever_phase2b.md`](docs/experiments/glclap_retriever_phase2b.md) | GigaSpeech-L retriever methodology and results |
| [`docs/architecture-decisions/`](docs/architecture-decisions/) | Architecture Decision Records (ADRs) |
| [`docs/glossary.md`](docs/glossary.md) | Terminology reference |
| [`docs/references/README.md`](docs/references/README.md) | Links to cited papers |
| [`notebooks/keyword_prompt_4way.ipynb`](notebooks/keyword_prompt_4way.ipynb) | Final rare-KL 4-way comparison notebook |
| [`AGENTS.md`](AGENTS.md) | Short contributor handoff |

## License

MIT. See [`LICENSE`](LICENSE).
