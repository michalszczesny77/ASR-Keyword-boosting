# Documentation Index

This repository is an archived public snapshot of a research project. All documentation is in English.

## Top-level docs

| File | Purpose |
|---|---|
| [`../README.md`](../README.md) | Project overview, headline results, quick start, and architecture diagram. |
| [`eval-results.md`](eval-results.md) | Consolidated evaluation tables for LibriSpeech retrieval and Earnings-22 keyword biasing. |
| [`ROADMAP.md`](ROADMAP.md) | Closed / archival project phases and status. |
| [`glossary.md`](glossary.md) | Definitions for models, metrics, training modes, datasets, and methodology terms. |
| [`methodology-template.md`](methodology-template.md) | Template for scoping a new experiment. |
| [`future-work.md`](future-work.md) | Ideas captured for possible future experiments. |

## Experiments

| File | Purpose |
|---|---|
| [`experiments/baseline_results.md`](experiments/baseline_results.md) | Earnings-22 keyword-biasing baseline for Whisper-large-v3: v1, v2 anti-hallucination guards, and the final rare-KL 4-way comparison. |
| [`experiments/glclap_retriever_phase2b.md`](experiments/glclap_retriever_phase2b.md) | GLCLAP retriever training on GigaSpeech-L and keyword-biasing results (initial common-KL run and final rare-KL run). |

## Architecture and references

| File | Purpose |
|---|---|
| [`architecture.svg`](architecture.svg) | Pipeline diagram: audio / keyword encoders -> GLCLAP space -> Whisper prompt. |
| [`architecture-decisions/`](architecture-decisions/) | Architecture Decision Records (ADRs). |
| [`references/README.md`](references/README.md) | Links to cited papers (GLCLAP, BR-ASR). |

## Notebooks

| File | Purpose |
|---|---|
| [`notebooks/keyword_prompt_4way.ipynb`](../notebooks/keyword_prompt_4way.ipynb) | Final rare-KL 4-way comparison (no_prompt / oracle / glclap / random). |
| [`notebooks/baseline_results.ipynb`](../notebooks/baseline_results.ipynb) | v1 and v2 Earnings-22 baseline analysis. |
| [`notebooks/demos/`](../notebooks/demos/) | Frame-level retrieval visualizations for frozen and unfrozen models. |
| [`notebooks/evaluation/`](../notebooks/evaluation/) | Retrieval evaluation plots for frozen and unfrozen models. |

## Availability note

Raw checkpoints, datasets, and raw JSON/JSONL evaluation outputs are not included in this repository. Numbers reported in the docs and notebooks come from the original runs; configs and scripts are kept for reference.
