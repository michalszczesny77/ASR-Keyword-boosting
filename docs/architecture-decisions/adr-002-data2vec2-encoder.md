# ADR 002: Data2Vec2-large as the audio encoder

- **Status:** Accepted
- **Date:** 2026-04-18

## Context

GLCLAP is a two-tower contrastive model: an audio encoder and a text encoder, with trainable projection heads aligning them in a shared 512-dimensional space. The text side is fixed by the multilingual requirement (mBERT). The audio side has many viable candidates, and the choice affects training cost, retrieval quality, and downstream integration with ASR pipelines.

Requirements for the audio encoder:

- Self-supervised pre-training on speech (large unlabeled corpus), so that the encoder is meaningful without paired-data training.
- Raw waveform input at 16 kHz (no upstream mel-spectrogram feature extraction step to maintain or version-pin).
- Frame-level outputs at a temporal resolution useful for the local contrastive loss (max-pool over frames vs subtext).
- Strong public reproducibility (HuggingFace weights, well-documented).
- Compatible with an H100 80 GB memory budget for our batch sizes.

## Decision

Use `facebook/data2vec-audio-large` (~315M parameters) as the audio encoder. 50 Hz frame rate at the encoder output (20 ms per frame), raw 16 kHz waveform input.

## Alternatives considered

1. **Wav2Vec2-large** (`facebook/wav2vec2-large-960h`). Older architecture, primarily used for ASR-finetuned variants. Self-supervised quality is competitive but slightly behind Data2Vec2 on representation benchmarks. Rejected as the default; we still use Wav2Vec2-base inside `src/glclap/inference/alignment.py` for CTC forced alignment because that model is well-suited for that specific task.
2. **HuBERT-large.** Comparable to Data2Vec2 in size and quality. Rejected because Data2Vec2 has a unified multimodal-friendly objective (also used for vision and text variants), which we expected to give marginally better contrastive alignment with text and keeps the door open to a future Data2Vec2-text encoder if we want a fully unified architecture.
3. **Whisper encoder (frozen).** Strong audio representations from a supervised ASR objective. Rejected because Whisper takes mel-spectrogram input (extra preprocessing step + version-pinning), uses 30-second padded chunks that waste compute on short utterances, and is heavily biased toward ASR tasks rather than contrastive-friendly.
4. **Raw mel-spectrogram + CNN trained from scratch.** Rejected: no pre-training, would require orders of magnitude more compute and labeled data to reach competitive retrieval performance.
5. **CLAP audio encoder (HTSAT or similar).** Trained on AudioSet (general audio, not speech). Rejected because our domain is speech and a speech-pretrained encoder transfers better to LibriSpeech and TED-LIUM.
6. **Data2Vec2-base.** Smaller and faster. Rejected as the default; we keep large for headroom now that we are on H100. Base may be revisited if we want a cheaper edge-deployable retriever later.

## Consequences

**Accepted:**
- ~315M parameter encoder. Combined with mBERT-base (~178M) the full GLCLAP model is ~500M params before projections.
- Decent compute budget: unfrozen training on a single H100 80 GB fits `batch_size=80`; DDP 4xH100 fits `batch_size=64/GPU`.
- Raw waveform input means no mel parameters to version-pin and no on-disk feature caches.
- 50 Hz frame rate aligns conveniently with Wav2Vec2-base CTC (also 50 Hz), which lets us use forced alignment from a different model as ground truth for frame-level analysis (`src/glclap/inference/alignment.py`).

**Trade-offs:**
- Larger than strictly necessary for prototyping. Smoke tests on CPU are slow; we use very small batches and short audio for that.
- A100 40 GB cannot fit this encoder at training-scale batch (see ADR-001). H100 is required.
- HuggingFace weights for Data2Vec2 are not as battle-tested as Wav2Vec2; we have hit minor compatibility quirks (e.g., the `feature_extractor` vs `extract_features` attribute naming) and have to be careful with `transformers` version pins.

**Followups for future ADRs:**
- If domain-transfer to medical audio is weak with this encoder, consider re-training Data2Vec2 from scratch on medical audio or swapping to a domain-specific encoder.
- If on-device inference becomes a goal, revisit Data2Vec2-base.
