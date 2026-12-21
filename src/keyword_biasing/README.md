# `src/keyword_biasing/`

Keyword biasing for ASR. The module runs Whisper-large-v3 on Earnings-22 under four prompt configs (`no_prompt` / `random` / `oracle` / `glclap`), then scores the effect of keyword biasing with WER / K-WER / U-WER / Recall@KW / Precision@KW and paired bootstrap significance tests. The `glclap` config uses the trained `src/glclap/` retriever as the per-sample keyword selector.

Whisper-large-v3 only. Earnings-22 only.

See:
- `docs/experiments/baseline_results.md` - Earnings-22 baseline and final rare-KL 4-way results.
- `docs/experiments/glclap_retriever_phase2b.md` - GigaSpeech-L retriever methodology and results.
- `docs/eval-results.md` - consolidated metrics tables.
- `docs/architecture-decisions/adr-004-glclap-keyword-biasing-split.md` - why this is a sibling package to `src/glclap/`.

## Layout

```text
src/keyword_biasing/
├── data/
│   ├── earnings22_dataset.py     Earnings-22 loader (parquet), yields run_asr schema
│   └── extract_keywords.py       Rare-word keyword list builder (zipf rarity, case preserved, OOV included)
├── inference/
│   ├── run_asr.py                ASR orchestrator over (model, prompt-config) pairs, resumable JSONL output
│   ├── prompt_builder.py         Pack keywords into Whisper initial_prompt (224-BPE-token budget)
│   ├── retrieval.py              GLCLAP per-sample retrieval (keyword embeddings cache, top_k / threshold)
│   ├── mini_experiment.py        top_k-vs-threshold sweep to pick the glclap retrieval mode
│   ├── compute_metrics.py        WER, K-WER, U-WER, Recall@KW, Precision@KW (jiwer word alignment)
│   ├── bootstrap.py              Bootstrap CI + paired bootstrap p-value
│   ├── aggregate_metrics.py      Roll JSONLs into run-level metrics + diagnostics + paired comparisons
│   ├── per_keyword_breakdown.py  Per-keyword accuracy + gain vs no_prompt baseline
│   ├── preflight_gate.py         Methodology sanity gate (fails fast before an expensive full run)
│   └── asr_backends/
│       ├── base.py               ASRBackend interface
│       └── whisper_backend.py    faster-whisper (CTranslate2 fp16) backend, long-form chunking + anti-hallucination guards
├── models/                       (empty - this module wraps inference, no training here)
└── training/                     (empty)
```

## Prompt configs

- `no_prompt` - baseline, no `initial_prompt`.
- `random` - K random KL keywords (per-sample seeded), control for generic prompt/noise effects.
- `oracle` - KL keywords present in the reference transcript, upper bound on biasing.
- `glclap` - keywords retrieved per-sample by the GLCLAP audio-text retriever.

## Anti-hallucination guards (whisper_backend.py + run_asr.py)

- Temperature fallback `(0.0, 0.2, ..., 1.0)` on compression-ratio / log-prob trips, breaks keyword-repetition loops.
- Long-form chunking re-issues the same `initial_prompt` per 30s window so keyword influence is not diluted on long audio.
- Output-side filter (`run_asr._is_whisper_hallucination`) zeroes known boilerplate / empty / low-diversity hypotheses and flags `hallucination_filtered`.

## Dependency rules

- May import from `src.glclap` (retriever is the per-sample backend for the `glclap` config).
- May import from `src.common`.
- Must NOT be imported by `src.glclap` (one-way dependency).
- Heavy deps (faster-whisper, spaCy, jiwer, wordfreq) live in `requirements_keyword_biasing.txt` and are imported lazily.

## Where experiment outputs go

Outputs are gitignored and are not included in this repository. Paths use environment-style placeholders in the config (`${DATA_ROOT}`, `${OUTPUT_ROOT}`, `${CHECKPOINT_DIR}`, `${MODEL_ROOT}`, `${PROJECT_ROOT}`):

- Per-sample JSONL: `${OUTPUT_ROOT}/baseline_keyword_biasing/asr_whisper_<config>_earnings22.jsonl`
- Aggregate metrics: `${OUTPUT_ROOT}/baseline_keyword_biasing/aggregate_earnings22.json`
- Per-keyword breakdown: `${OUTPUT_ROOT}/baseline_keyword_biasing/per_keyword_breakdown_earnings22.json`
- Keyword list: `${OUTPUT_ROOT}/baseline_keyword_biasing/keywords_earnings22_rare.json`
