# Evaluation Results

Consolidated index of headline metrics. Raw checkpoints, datasets, and raw JSONL/JSON evaluation files are not included in this repository. The numbers below are reported from the original runs and can in principle be reproduced from the configs and scripts with access to the datasets and trained checkpoints.

## 1. GLCLAP retrieval (LibriSpeech test-clean)

Protocol: hard retrieval, 5 positive + 95 negative keywords, same-speaker negatives (with fallback to other speakers), 614 samples of at least 10 seconds, stop words filtered, minimum word length 3.

| Date | Checkpoint | Config | AUC-ROC | Best F1 | Score gap | Avg pos | Avg neg |
|---|---|---|---|---|---|---|---|
| 2026-05-04 | `frozen_v1.pt` | `configs/glclap/base/frozen_base_mvp.yaml` | 0.870 | 0.421 | 0.055 | 0.483 | 0.428 |
| 2026-05-07 | `unfrozen_ddp_v1.pt` | `configs/glclap/hardware/unfrozen_ddp_h100_wcss.yaml` | 0.998 | 0.907 | 0.200 | 0.593 | 0.393 |

Headline: encoder finetuning is essential. The frozen projection-only model barely separates same-speaker keywords; the unfrozen DDP model reaches near-perfect AUC and production-viable F1.

### Frame-level localization (single sample, content words only, 5 pos + 95 neg)

CTC ground truth via `src/glclap/inference/alignment.py` (Wav2Vec2-base forced alignment).

| Model | Keywords found in GT | Top-1 diagonal | Top-3 diagonal | Mean localization error |
|---|---|---|---|---|
| Frozen v1 | 2/5 | 47% (7/15) | 73% (11/15) | 1.19 s |
| Unfrozen DDP v1 | 4/5 | 93% (14/15) | 100% (15/15) | 0.08 s |

See `notebooks/demos/retrieval_demo_unfrozen.ipynb` for the visualization.

## 2. Keyword biasing on Earnings-22 (Whisper-large-v3)

Model: Whisper-large-v3 via faster-whisper (`large-v3`, beam 5, temperature 0 with fallback ladder, anti-hallucination guards enabled). Dataset: Earnings-22 chunked into 57,391 segments. Primary population: keyword-bearing subset (n=9,078, 15.8% of segments for the rare keyword list). Statistics: paired bootstrap, 1,000 iterations (CI seed 42, paired p-value seed 43).

### Final rare-KL 4-way run (801 rare words)

Keyword list: 801 genuinely rare words (`zipf < 3.0` including OOV, case preserved, one surface form each; surface matching for oracle selection and K-WER). Random control uses K=10. GLCLAP retriever: GigaSpeech-L trained, threshold 0.7, local frame-level head. This is the final headline result.

| Method | WER (kw-bearing) | K-WER | U-WER | Recall@KW | Precision@KW | OOV K-WER | OOV Recall |
|---|---|---|---|---|---|---|---|
| `no_prompt` | 30.56% | 57.38% | 27.87% | 56.4% | 94.0% | 15.44% | 16.4% |
| `oracle` | 29.36% | 52.52% | 27.22% | 61.2% | 94.1% | 13.14% | 30.0% |
| `glclap` | 30.18% | 54.66% | 27.85% | 56.7% | 84.0% | 14.30% | 19.1% |
| `random` | 34.38% | 56.74% | 32.08% | 53.0% | 44.0% | 14.56% | 16.6% |

Paired deltas versus `no_prompt` (keyword-bearing subset, negative = better):

| Comparison | WER | K-WER | U-WER |
|---|---|---|---|
| `oracle` - `no_prompt` | -1.20pp (p < 1e-4) | -4.87pp (p < 1e-4) | -0.64pp (p = 0.002) |
| `glclap` - `no_prompt` | -0.38pp CI[-0.72,-0.06] (p = 0.018) | -2.75pp CI[-3.87,-1.68] (p < 1e-4) | -0.02pp (ns) |
| `random` - `no_prompt` | +3.83pp (p < 1e-4) | -0.64pp (ns) | +4.23pp (p < 1e-4) |

Distance to ceiling and retrieval quality:

- `oracle` - `glclap`: WER -0.82pp, K-WER -2.12pp (both significant).
- `glclap` recovers **31.9%** of the oracle WER gain on the keyword-bearing subset.
- `glclap` retrieval against oracle keywords: Recall **20.1%**, Precision **13.6%**, F1 **14.9%** (about 1.6 keywords per segment).
- Full set (n=57,391): `glclap` - `no_prompt` +0.04pp (not significant); `oracle` -0.22pp; `random` +10.25pp. Rare words are rare, so overall WER moves less than 0.5pp.
- Soft-prompt ceiling: even oracle leaves K-WER 52.52% and OOV recall at 30.0%; `initial_prompt` is a hint, not hard keyword injection.

### Earlier common-KL baseline (v1, v2, and initial glclap run)

The original baseline used a 2,277-word common financial keyword list (`zipf < 4.5`, lowercase, OOV excluded; 58.0% keyword-bearing, n=33,266) and random K=20.

- v1 (no anti-hallucination guards): `oracle` WER -1.74pp CI[-2.42,-1.19] (p < 1e-4), `random` WER +5.87pp; K-WER -1.22pp (p = 0.106, ns).
- v2 (anti-hallucination guards): `oracle` WER -0.85pp CI[-1.06,-0.65] (p < 1e-4), K-WER -1.49pp CI[-2.01,-0.94] (p < 1e-4), `random` WER +6.62pp (p < 1e-4). Full set: `oracle` WER -0.55pp, `random` +7.52pp.
- Initial GigaSpeech-L `glclap` run on the same common KL: `glclap` - `no_prompt` WER -0.015pp CI[-0.23,+0.19] (p = 0.89, ns), recovering 1.8% of the oracle ceiling; retrieval against oracle: Recall 27.7%, Precision 20.5%, F1 21.2%.

The rare-KL rebuild corrected the common-word ceiling artifact; absolute K-WER is not directly comparable between the common KL and the harder rare KL, only deltas are.

## 3. Reproducibility notes

- Entry points: `src/glclap/training/main_frozen.py`, `src/glclap/training/main_unfrozen.py`, `src/glclap/inference/eval_retrieval.py`, `src/keyword_biasing/inference/run_asr.py`, `src/keyword_biasing/inference/aggregate_metrics.py`.
- Hardware configs use `${DATA_ROOT}`, `${OUTPUT_ROOT}`, `${CHECKPOINT_DIR}`, `${MODEL_ROOT}`, and `${PROJECT_ROOT}` placeholders. Override or edit them for your environment.
- Dataset and checkpoint artifacts are gitignored and absent from this snapshot.
