# Roadmap and Status

Status: **archived / closed research project**. The phases below record what was completed before the public snapshot.

## Phase 1: MVP + GLCLAP training and evaluation (DONE)

Period: 2026-04-18 to 2026-05-08.

- [x] Repo init and architecture: Data2Vec2-large + mBERT, 512-d projections, learnable temperature.
- [x] Full pipeline: data loading, training, inference, retrieval.
- [x] A100 40 GB OOM identified; training moved to H100 80 GB (see `architecture-decisions/adr-001-h100-not-a100.md`).
- [x] Code review pass: 14 bugs fixed (pooling, frozen eval mode, temperature clamp, frame masking, AUC tie handling, NaN/Inf guards, cosine LR + warmup).
- [x] Frozen v1 training complete (50 epochs, batch 128, H100).
- [x] Unfrozen DDP v1 training complete (30 epochs, batch 64/GPU x 4, effective 256).
- [x] Hard-protocol LibriSpeech evaluation: frozen AUC 0.870 / F1 0.421; unfrozen DDP AUC 0.998 / F1 0.907.
- [x] CTC forced alignment added (`src/glclap/inference/alignment.py`); retrieval demo notebooks updated.

## Phase 2: Keyword biasing on Earnings-22 + Whisper-large-v3 (DONE)

Goal: measure whether keyword prompting reduces WER and whether GLCLAP-retrieved keywords approach the oracle ceiling.

- [x] Earnings-22 pipeline and Whisper-large-v3 backend (faster-whisper, anti-hallucination guards).
- [x] Baseline v1/v2 with 2,277-word keyword list: oracle WER -1.74pp (v1) / -0.85pp (v2), K-WER -1.49pp (v2); random control hurts.
- [x] GigaSpeech-L retriever training and local frame-level head fix.
- [x] Rare-KL rebuild (801 rare, case-preserved, OOV-inclusive words) and final 4-way comparison: `oracle` K-WER -4.87pp, `glclap` K-WER -2.75pp (p < 1e-4), WER -0.38pp (p = 0.018), 31.9% of oracle WER gain.
- [x] Deliverable notebook `notebooks/keyword_prompt_4way.ipynb` and results in `docs/experiments/baseline_results.md` §8.

## Phase 3: Retriever integration and evaluation (DONE)

- [x] GigaSpeech-L training (~2,500 h, 4xH100 single node, 6 epochs).
- [x] GigaSpeech dataset adapter and index cache.
- [x] Retrieval wrapper with keyword embedding cache and local frame-level scoring.
- [x] Full Earnings-22 evaluation of real retriever (`glclap`) against no_prompt/oracle/random.

## Phase 4: Domain transfer, scaling, multi-language (FUTURE / OUT OF SCOPE)

Open ideas captured in `docs/future-work.md`: retrieval precision improvements, harder biasing mechanisms (shallow fusion / decoder biasing), multi-word keywords, ASR-error mining, other ASR backends, domain transfer, and scaling beyond GigaSpeech-L.

## Archived status

The project is closed. Headline results and limitations are summarized in `README.md` and `docs/eval-results.md`.
