# Glossary

Definitions for terms used across this project. Grouped by category. One to three sentences per entry, with cross-references where useful.

---

## Models and Architecture

**GLCLAP** - Global-Local Contrastive Language-Audio Pretraining. Two-tower contrastive model (audio + text) with a symmetric InfoNCE loss that has a global branch (pooled audio vs full transcript) and a local branch (audio frames vs random word span, max-pooled over time). Implementation: `src/glclap/models/glclap.py`.

**Data2Vec2-large** - Self-supervised speech encoder from Meta, 315M params, raw-waveform input at 16 kHz, 50 Hz frame rate. Used as the audio backbone in GLCLAP. See `src/glclap/models/encoders.py::AudioEncoder` and `architecture-decisions/adr-002-data2vec2-encoder.md`.

**mBERT** - `bert-base-multilingual-uncased`, used as the text encoder. Supports multilingual text out of the box, which keeps the option open for multi-language retrieval later. See `src/glclap/models/encoders.py::TextEncoder`.

**Projection head** - Linear layer (encoder dim -> 512) followed by L2 normalization. One per modality (audio, text). Always trainable in both frozen and unfrozen modes. See `src/glclap/models/projections.py`.

**Learnable temperature** - Scalar that scales the similarity matrix before softmax. Stored in log space with min/max clamps (0.01, 100.0) for gradient flow at the boundaries. See `src/glclap/models/losses.py::LearnableTemperature`.

**Whisper-large-v3** - OpenAI's encoder-decoder ASR model. We use the `faster-whisper` (CTranslate2) build for fp16 inference at ~50x RTF on H100. Biasing mechanism: `initial_prompt: str` capped at 224 BPE tokens.

**Parakeet-TDT-1.1B** - NVIDIA NeMo's Transducer-Decoder-Token (TDT) ASR model. Biasing mechanism: `hotwords: list[str]` that modifies scores during beam search (stronger than a soft prompt). No token budget.

**Canary, wav2vec2-CTC, NeMo Conformer** - Additional ASR backends planned for v2 behind the `ASRBackend` interface. Out of scope for the current baseline experiment.

---

## Metrics

**WER** - Word Error Rate. Standard `(Substitutions + Deletions + Insertions) / NumWordsInRef`. Computed with `jiwer.wer`.

**K-WER** - Keyword WER. WER computed only on positions in the reference whose keyword key is in the keyword list. Diagnoses whether biasing helps where it should. Custom implementation in `src/keyword_biasing/inference/compute_metrics.py`.

**U-WER** - Unbiased WER. WER on the complement: positions in the reference whose lemma is NOT in the keyword list. Detects collateral damage from biasing.

**Recall@KW** - Fraction of reference keywords correctly transcribed (case-insensitive, lemma-match).

**Precision@KW** - Fraction of hypothesis tokens claimed as keywords that were actually correct.

**AUC-ROC** - Area Under the Receiver Operating Characteristic curve. Tie-aware trapezoidal computation in our eval. Threshold-free measure of retriever discriminative ability.

**F1** - Harmonic mean of precision and recall at a given decision threshold. We report best-F1 across the threshold sweep.

**Score gap** - Mean similarity of positive (in-utterance) keywords minus mean similarity of negative keywords. Diagnoses the operating margin even when AUC is saturated.

---

## Training

**Frozen mode** - Encoders run in eval mode under `torch.no_grad()`; only projection heads + temperature are trainable. Smaller checkpoints (projection heads only). See `src/glclap/training/frozen.py` and `architecture-decisions/adr-003-frozen-unfrozen-split.md`.

**Unfrozen mode** - Encoders also trainable, with discriminative learning rate (encoder LR << projection LR). Full-model checkpoints (~2.5 GB). See `src/glclap/training/unfrozen.py`.

**Discriminative LR** - Different learning rates per parameter group. In our unfrozen setup: encoders 1e-5, projections 5e-4, temperature 5e-4 with no weight decay.

**DDP** - Distributed Data Parallel. We use 4xH100 (effective batch 256 = 64/GPU x 4). Cross-GPU contrastive loss requires `all_gather` with gradient preservation (OpenCLIP pattern). See `src/glclap/training/distributed.py`.

**Contrastive loss** - Symmetric InfoNCE: cross-entropy on a similarity matrix where the diagonal is positive and everything off-diagonal is negative. Computed twice (audio->text and text->audio) and averaged. See `src/glclap/models/losses.py::SymmetricContrastiveLoss`.

**Global / local loss** - Two branches of the GLCLAP loss. Global: pooled audio embedding vs pooled full-transcript embedding. Local: per-frame audio embeddings vs a random word span ("subtext"), reduced by max-pool over time. Both are masked for padding.

**Subtext** - A random contiguous word span (1 to 5 words) sampled from the transcript each epoch as a data augmentation for the local loss. See `src/glclap/data/subtext.py`.

**Masked mean pooling** - Average over valid (non-padded) token/frame positions. Used for both audio and text pooling (we do not use the CLS token).

**Audio length bucketing** - Batch sampler that groups samples by audio length to minimize padding. Has a distributed variant for DDP that partitions buckets across ranks with `drop_last=True` for equal batch counts per rank. See `src/glclap/data/dataloader.py`.

**Gradient checkpointing** - Trades compute for memory by re-running forward during backward. With DDP we use `use_reentrant=False` (reentrant conflicts with DDP backward hooks).

**Atomic checkpoint writes** - Write to a tempfile, then `os.replace` into the target path. Avoids partial-write corruption on lustre during preemption or job kills.

---

## Datasets

**LibriSpeech** - Read English audiobooks, 16 kHz. We use `train-clean-100 + train-clean-360` (~460 h) for training, and `test-clean` for retrieval evaluation. Clean speech, narrow vocabulary, easy.

**TED-LIUM 3** - English TED talks, ~452 h, ~250k utterances. Used in an early pilot; abandoned because Whisper-large already handled the domain well and left little biasing headroom.

**GigaSpeech** - Weakly labeled English audio from YouTube, podcasts, and audiobooks. The L subset (~2,500 h) was used to train the final GigaSpeech-L GLCLAP retriever; the XL split (~10k h) was left for future scaling work.

---

## Methodology

**Oracle prompt** - Prompt built from keywords that actually appear in the ground-truth transcript of the sample. Ceiling for any per-sample retriever.

**Global prompt** - One static prompt with the top-K most frequent keywords from the dataset, used for every sample. Simple baseline that bypasses retrieval.

**Retrieval-based prompt (`glclap`)** - Per-sample prompt built from top-K (or above-threshold) keywords returned by the GLCLAP retriever for that audio. Real-world condition.

**Random prompt** - K randomly sampled keywords from the keyword list, fixed seed. Sanity baseline: if WER changes vs `no_prompt`, the effect is from prompt presence, not relevance.

**Bootstrap 95% CI** - Resample per-sample metric values with replacement (n=1000+), compute the metric mean each iteration, take the 2.5 and 97.5 percentiles. Reports uncertainty for any aggregate metric.

**Paired bootstrap p-value** - For two conditions evaluated on the same samples, compute per-sample deltas, resample deltas with replacement, two-sided test on the resampled mean. Avoids assuming independence between conditions.

**Same-speaker negatives** - In our hard retrieval eval, the negative keyword pool is drawn from the same speaker's other utterances. Much harder than cross-speaker negatives because acoustic style is similar.

**CTC forced alignment** - Per-word timestamps from a Wav2Vec2-base CTC model via `torchaudio.functional.forced_align`. Used as ground truth for frame-level localization analysis. See `src/glclap/inference/alignment.py`.

---

## Infrastructure

**HPC cluster** - Training and evaluation ran on H100 80 GB GPUs (4xH100 single node for GigaSpeech-L training and DDP runs; 1xH100 for evals). Hardware configs and SLURM scripts use environment-variable placeholders for paths and account settings.

**Shared filesystem** - Dataset index caches are stored as JSON because calling `sf.info()` on many small files on a shared filesystem is slow. Large temporary staging uses node-local scratch (`TMPDIR`).

**Container runtime** - Apptainer/Singularity containers were used on the cluster; the container image path is configurable via `CONTAINER_IMAGE`.

**SLURM** - Workload manager used for training and evaluation jobs. Job scripts live in `scripts/slurm/` and use placeholders such as `${PROJECT_ROOT}`, `${DATA_ROOT}`, `${OUTPUT_ROOT}`, `${CHECKPOINT_DIR}`, `${LOG_DIR}`, `${LIBS_ROOT}`, `${CONTAINER_IMAGE}`, and `${BIND_MOUNT}`.
