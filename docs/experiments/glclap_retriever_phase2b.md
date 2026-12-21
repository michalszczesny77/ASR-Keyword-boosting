# GLCLAP Retriever (GigaSpeech-L) and Keyword-Biasing Evaluation

**Status:** archived snapshot; runs complete. Companion documents: [`baseline_results.md`](baseline_results.md), [`../eval-results.md`](../eval-results.md).

## 1. Goal

The baseline experiments showed that an oracle keyword prompt (keywords known to occur in the ground-truth transcript) improves Whisper-large-v3 on Earnings-22, while random keywords hurt. This experiment asks the next question: can a real, audio-conditioned GLCLAP retriever pick useful per-segment keywords and recover part of that oracle gain?

Two validation runs are reported below:

1. **Initial run (common KL, 2,277 words):** a null result for `glclap` (-0.015pp WER, not significant; 1.8% of the oracle ceiling) caused by low retrieval precision and a keyword list dominated by common words.
2. **Final run (rare KL, 801 words):** `glclap` significantly reduces K-WER (-2.75pp, p < 1e-4) and WER (-0.38pp, p = 0.018), recovering 31.9% of the oracle WER gain.

## 2. Retriever

- **Architecture:** Data2Vec2-large audio encoder + mBERT text encoder (`bert-base-multilingual-uncased`), both unfrozen, 512-d projection heads, learnable temperature, symmetric global + local InfoNCE loss.
- **Training data:** GigaSpeech subset L (~2,500 h, audiobooks + podcasts + YouTube speech).
- **Training setup:** 4xH100 single node, DDP with cross-GPU all-gather and gradient preservation, batch 64/GPU, effective batch 256 (256 positives + 65,280 in-batch negatives per step), discriminative LR (encoders 1e-5, projections/temperature 5e-4), cosine schedule with 1,000 warmup steps, 6 epochs, seed 13. Best validation loss 0.788 at epoch 5; epoch 6 ran at LR 0 and validation loss rose to 0.839.
- **Retrieval scoring:** local frame-level head, max cosine over audio frames, threshold 0.7. Keyword spotting is a local task; scoring with the global pooled-audio head compressed similarities and collapsed retrieval quality (smoke F1 0.025 vs 0.204 with the local head). Threshold 0.7 was selected by a 500-segment sweep maximizing F1.
- **Why GigaSpeech-L:** the LibriSpeech-trained unfrozen DDP retriever did not generalize out of domain (best F1 0.0144 on TED-LIUM (out of domain)). GigaSpeech-L improved retrieval F1 on Earnings-22 by roughly an order of magnitude.

## 3. ASR evaluation setup

- **ASR model:** Whisper-large-v3 via faster-whisper (`large-v3`, beam 5, temperature 0 with fallback ladder 0.0 -> 1.0, `condition_on_previous_text=false`, `compression_ratio_threshold=2.4`, `log_prob_threshold=-1.0`, repetition-loop output filter).
- **Dataset:** Earnings-22 chunked into 57,391 segments (same universe as the baseline).
- **Prompt configs:** `no_prompt` (floor), `oracle` (ground-truth keywords, ceiling), `glclap` (retrieved keywords), `random` (random keyword control).
- **Statistics:** paired bootstrap with 1,000 iterations (CI seed 42, paired p-value seed 43); line-index pairing verified with 0/2000 reference mismatches.
- **Metrics:** WER (all and keyword-bearing subset), K-WER, U-WER, Recall@KW, Precision@KW, OOV recall and OOV K-WER.

## 4. Initial common-KL run (2,277 words)

Keyword list: 2,277 financial-jargon words (`zipf < 4.5`, lowercase, OOV excluded). Keyword-bearing subset: 33,266 / 57,391 segments (58.0%). Random K=20.

| Config | WER (kw-bearing) | K-WER | U-WER | Recall@KW | Precision@KW |
|---|---|---|---|---|---|
| `no_prompt` | 30.21% | 32.16% | 29.23% | 76.69% | 90.07% |
| `oracle` | 29.35% | 30.66% | 28.55% | 77.94% | 90.42% |
| `glclap` | 30.19% | 33.19% | 29.00% | 75.41% | 85.99% |
| `random` | 36.83% | 41.89% | 35.38% | 66.29% | 74.93% |

Paired deltas vs `no_prompt` (keyword-bearing subset):

| Comparison | WER | K-WER | U-WER |
|---|---|---|---|
| `oracle` - `no_prompt` | -0.85pp CI[-1.06,-0.65] (p < 0.001) | -1.49pp CI[-2.01,-0.94] (p < 0.001) | -0.68pp (p < 0.001) |
| `random` - `no_prompt` | +6.62pp CI[+6.25,+6.97] (p < 0.001) | +9.73pp (p < 0.001) | n/a |
| `glclap` - `no_prompt` | -0.015pp CI[-0.23,+0.19] (p = 0.89, ns) | +1.02pp CI[+0.34,+1.87] (p < 0.001) | -0.23pp CI[-0.43,-0.03] (p = 0.028) |

Full set: `glclap` - `no_prompt` +0.19pp CI[-0.20,+0.58] (p = 0.38, ns). `glclap` retrieval against oracle keywords: Recall 27.7%, Precision 20.5%, F1 21.2% (~3.0 retrieved keywords per segment vs 1.9 oracle). Distance to ceiling recovered: 1.8%.

Diagnosis: domain adaptation improved retrieval F1 from the out-of-domain floor (0.0144) to 0.21 (~15x), but at ~20% precision the retriever injected too many wrong keywords. The K-WER/U-WER split showed the expected pattern: a small context-priming benefit at non-keyword positions (U-WER -0.23pp) canceled by keyword-position harm (K-WER +1.02pp).

## 5. Final rare-KL run (801 words)

The keyword list was rebuilt to target genuinely rare words: `zipf < 3.0` (naturally including OOV), case preserved, one surface form per word, minimum corpus count 5, annotation tags excluded. Final list: 801 words (61% cased, 129 OOV included). Oracle selection and K-WER matching use surface matching (`transcript_keys`, no spaCy lemmatization). Random K=10. Keyword-bearing subset: 9,078 / 57,391 segments (15.8%). Same Whisper backend and guards as v2.

### Per-config metrics (keyword-bearing subset, n=9,078)

| Metric | `no_prompt` | `oracle` | `glclap` | `random` |
|---|---|---|---|---|
| WER (kw-bearing) | 30.56% | 29.36% | 30.18% | 34.38% |
| K-WER | 57.38% | 52.52% | 54.66% | 56.74% |
| U-WER | 27.87% | 27.22% | 27.85% | 32.08% |
| Recall@KW | 56.4% | 61.2% | 56.7% | 53.0% |
| Precision@KW | 94.0% | 94.1% | 84.0% | 44.0% |
| OOV Recall | 16.4% | 30.0% | 19.1% | 16.6% |
| OOV K-WER | 15.44% | 13.14% | 14.30% | 14.56% |

### Paired deltas vs `no_prompt` (keyword-bearing subset, negative = better)

| Comparison | WER | K-WER | U-WER |
|---|---|---|---|
| `oracle` - `no_prompt` | -1.20pp (p < 1e-4) | -4.87pp (p < 1e-4) | -0.64pp (p = 0.002) |
| `glclap` - `no_prompt` | -0.38pp CI[-0.72,-0.06] (p = 0.018) | -2.75pp CI[-3.87,-1.68] (p < 1e-4) | -0.02pp (ns) |
| `random` - `no_prompt` | +3.83pp (p < 1e-4) | -0.64pp (ns) | +4.23pp (p < 1e-4) |

Relationship to ceiling and retrieval quality:

- `oracle` - `glclap`: WER -0.82pp CI[-1.20,-0.42], K-WER -2.12pp (both significant).
- `glclap` recovers **31.9%** of the oracle WER gain on the keyword-bearing subset.
- `glclap` retrieval against oracle keywords: Recall **20.1%**, Precision **13.6%**, F1 **14.9%** (~1.6 keywords per segment).
- Full set (n=57,391): `glclap` - `no_prompt` +0.04pp (ns); `oracle` -0.22pp; `random` +10.25pp.

Because the keyword list, matcher, and subset all changed, absolute K-WER is not directly comparable between the common-KL and rare-KL runs (baseline K-WER about 57% vs 32% on the common KL). Deltas are the comparable quantity.

## 6. Lessons and limitations

- **Domain adaptation worked at the retrieval level, but precision is the bottleneck.** Final retrieval precision is 13.6% and recall is 20.1%; most retrieved keywords are wrong. The retriever nevertheless helps significantly on rare words because rare false positives do not hurt non-keyword positions (U-WER ns), while correct rare keywords fix meaningful errors.
- **The soft-prompt mechanism has an OOV ceiling.** Even oracle keywords leave K-WER at 52.52% and OOV recall at 30.0%. Whisper's `initial_prompt` is a hint, not hard injection.
- **Always evaluate on the right keyword distribution.** The initial common-word list had little oracle headroom (Whisper already transcribed most words), producing a misleading null result for the trained retriever. Rebuilding the list around genuinely rare/OOV words restored the true ceiling and reversed the conclusion.
- **Head choice matters.** The global pooled-audio head produced compressed similarities and near-floor retrieval; the local frame-level head (max cosine over frames) is required for keyword spotting.
- **Overall WER movement is small.** Rare words are rare (15.8% of segments), so full-set WER moves less than 0.5pp. K-WER and keyword-bearing WER are the decision-relevant metrics.
- **Next levers identified:** improve retrieval precision (calibrated threshold, re-ranking, keyword-spotting objective, ASR-error mining) and/or test harder injection mechanisms (shallow fusion, lattice/decoder biasing) for the OOV cap.

## 7. Artifacts

Raw outputs, checkpoints, and datasets are not included in this repository. The deliverable notebook is `notebooks/keyword_prompt_4way.ipynb`; summary metrics are in `docs/eval-results.md`.
