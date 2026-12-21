# Earnings-22 Keyword-Biasing Baseline - Results (v1, v2, and final rare-KL)

**Date:** 2026-05-31 (v1); updated with v2 anti-hallucination guards and the final 2026-06 rare-KL 4-way run.
**Status:** Archived; all runs complete. The final headline result is the rare-KL 4-way comparison in §8. Raw JSONL/JSON outputs are not included in this repository.
**Model:** Whisper-large-v3 (faster-whisper, `large-v3`, beam=5, temperature=0, `condition_on_previous_text=false`).
**Dataset:** Earnings-22 (`revdotcom/earnings22`), chunked into 57,391 segments.

---

## 1. Goal & hypotheses

The question this baseline answers: **does injecting a keyword prompt into a modern, heavily-trained ASR model (Whisper-large-v3) reduce WER on a hard, domain-specific audio source?** And if it does, **is the gain coming from the keywords being *correct* for that segment, or merely from the act of priming the model with any plausible domain vocabulary?**

We test these via three prompt configs and a paired design:

- **H0:** the keyword prompt does not change WER/K-WER significantly.
- **H1a:** an oracle keyword prompt (keywords known to be present in the ground truth) improves WER significantly.
- **H1b (correctness vs format):** if the gain were a generic priming/format artifact, a *random* keyword prompt would also help. If random instead hurts, the oracle gain is attributable to keyword correctness, not prompt format.

This run replaces the earlier TED-LIUM 3 attempt, which was a wash (oracle - no_prompt dWER -0.07pp, p=0.60): Whisper-large already knew TED vocabulary and the acoustics were too clean to leave room for biasing (see the early TED-LIUM pilot notes in docs/experiments/baseline_results.md). Earnings-22 (financial calls, multi-accent, conference-call audio, published Whisper-large-v3 WER ~10.9%) was chosen specifically to leave that room.

---

## 2. Setup

### Keyword list (KL)

Built from the Earnings-22 transcripts via the standard pipeline (`src/keyword_biasing/data/extract_keywords.py`): lowercase + strip markers, spaCy (`en_core_web_md`) tokenize + lemma + POS, keep NOUN/PROPN plus NER entities (PERSON/ORG/LOC/MISC), then a rarity filter `zipf_frequency(lemma) < 4.5` AND `local_count >= 5`.

- **KL size:** 2,277 keywords (financial jargon: `margin`, `capex`, `slide`, tickers, company/sector terms).
- **Rarity threshold:** zipf < 4.5 (auto-retune landed at 4.5 on first build).
- **Coverage:** 58.0% of segments are keyword-bearing (33,266 / 57,391). This is above the 30-40% target band; a coverage warning was logged (consider zipf 3.5), but the segment universe is fixed for v1 and the keyword-bearing subset is the primary analysis population.

### Prompt configs

| Config | What the ASR receives | Purpose |
|---|---|---|
| `no_prompt` | `initial_prompt=None` | Baseline |
| `oracle` | KL words present-by-lemma in this segment's GT, in canonical surface form (natural length 0-6) | **Perfect-retrieval ceiling**: the upper bound any per-segment retriever could reach |
| `random` | 20 random KL words (seed=42, per-segment deterministic) | Control: does *any* keyword list help, regardless of correctness? |

The `oracle` config is a **ceiling, not a real retriever**: it is given exactly the keywords that the segment actually contains. It establishes the maximum achievable benefit of perfect per-segment retrieval, which is the target the GLCLAP retriever (Phase 3) must approach. `random` is the format/priming control at a fixed K=20.

### Analysis protocol

- Primary population: the **keyword-bearing subset** (n=33,266), where prompts can actually matter. Full-set numbers (n=57,391) reported alongside.
- **All pairing is by line index**, not `sample_id` (see Caveats): ref alignment across the three JSONLs was verified, 0/2000 mismatches.
- WER via a simple normalizer (lowercase + strip punctuation + strip TED markers; no number/contraction normalization).
- Paired bootstrap, 1000 iterations, seed 42 (paired p-value decorrelated at seed 43).

---

## 3. Results

### Per-config metrics

| Config | WER (all, n=57k) | WER (kw-bearing, n=33k) | K-WER | U-WER | Recall@KW | Prec@KW |
|---|---|---|---|---|---|---|
| `no_prompt` | 40.58% | 32.53% | 33.53% | 31.60% | 76.77% | 88.39% |
| `oracle`    | 39.57% | 30.79% | 32.31% | 29.80% | 78.18% | 88.13% |
| `random`    | 46.14% | 38.40% | 42.93% | 37.12% | 64.96% | 72.04% |

### Paired bootstrap deltas (1000 iter, keyword-bearing subset)

| Comparison | dWER | 95% CI | p | Verdict |
|---|---|---|---|---|
| `oracle` - `no_prompt` | **-1.74pp** | [-2.42, -1.19] | **< 0.0001** | significant improvement (imp 6168 / reg 4831) |
| `random` - `no_prompt` | **+5.87pp** | [+5.22, +6.44] | **< 0.0001** | random significantly **hurts** |
| `oracle` - `random` | -7.61pp | [-8.13, -7.07] | < 0.0001 | oracle vs control |

**Full set:** `oracle` - `no_prompt` dWER **-1.00pp** CI[-1.38, -0.63] p < 0.0001; `random` - `no_prompt` +5.55pp p < 0.0001.

### Error decomposition (oracle - no_prompt, keyword-bearing)

| Component | delta | 95% CI | p | |
|---|---|---|---|---|
| U-WER (non-keyword positions) | **-1.78pp** | - | **< 0.0001** | significant |
| K-WER (keyword positions) | -1.22pp | [-2.51, +0.19] | 0.106 | not significant (trend) |

For the random control, K-WER moves the wrong way hard: `random` - `no_prompt` K-WER **+9.39pp** CI[+8.21, +10.40] p < 0.0001.

---

## 4. Interpretation

**Oracle keyword prompting significantly reduces WER on Earnings-22** (-1.74pp on the keyword-bearing subset, -1.00pp full set, both p < 0.0001). This rejects H0 and supports H1a. Unlike TED-LIUM, this domain has the headroom for biasing to matter.

**The random control significantly *hurts* WER** (+5.87pp, p < 0.0001). Because a random keyword list with identical format and length distribution makes things worse, the oracle gain cannot be a generic priming or formatting artifact - it is driven by the keywords being *correct* for the segment. This is the key methodological result: it isolates **keyword correctness** as the causal lever and validates the pivot to a real retriever.

**Mechanism.** The improvement is carried mostly by **U-WER** (non-keyword positions, -1.78pp, significant), not by the keyword positions themselves (K-WER -1.22pp, p=0.106, not significant). In other words the dominant effect is **domain/context priming**: correct domain vocabulary in the prompt steers the whole decode toward the right register, helping surrounding words, with a smaller direct lift on the keyword tokens (Recall@KW 76.8% -> 78.2%).

**Why K-WER is flat.** The expected direct keyword gain is offset by hard-segment hallucinations - repetition loops on difficult conference-call audio that inflate K-WER even when the right keyword is recovered elsewhere. This is a v1 artifact: v1 ran with **no anti-hallucination guards**. The in-flight v2 re-run adds those guards and is expected to recover the K-WER signal (the trend is already negative).

---

## 5. Caveats

1. **Absolute WER is inflated by the normalizer.** WER uses a simple normalizer (lowercase + strip punctuation + TED markers), with no number or contraction normalization, so the absolute figures (~30-46%) sit well above the ~10.9% Whisper-normalizer leaderboard number. The **deltas are valid** because both sides of every comparison use identical normalization.
2. **`sample_id` is not globally unique.** In the chunked format `sample_id` is a per-file segment index (1,166 unique values across 57,391 lines). All pairing is therefore done **by line index**, which is safe here given deterministic iteration order and the verified ref alignment (0/2000 mismatch). A composite id (`file_id` + `segment_id`) is needed before any `sample_id`-keyed join or resume.
3. **Oracle is a ceiling, not a real retriever.** It is handed the segment's actual keywords. It bounds the benefit of *perfect* per-segment retrieval; a real GLCLAP retriever will land somewhere between `no_prompt` and `oracle`. The point of v1 is to confirm the ceiling is non-trivial and that the gain mechanism is correctness-driven before investing in the retriever.
4. **v1 has no anti-hallucination guards.** Repetition-loop hallucinations on hard segments offset the keyword-position gain (see K-WER). v2 with guards is reported in §7.

---

## 6. Conclusion

The baseline meets its gate. On a genuinely hard domain (Earnings-22), an oracle keyword prompt produces a **statistically significant WER reduction**, and the random control **significantly hurts**, proving the gain comes from keyword **correctness** rather than prompt format. The perfect-retrieval ceiling is real and worth chasing.

This clears the decision gate to proceed to **Phase 3: GigaSpeech retrain of the GLCLAP retriever + the real `glclap` config**. The open question for v1 of the paper - "is per-segment keyword biasing of Whisper-large worth a real retriever on a hard domain?" - is answered yes. The remaining work is to show how close a trained retriever can get to this ceiling, and to confirm the K-WER signal recovers once hallucination guards are in place (v2).

---

## 7. v2: anti-hallucination guards (robustness re-run)

**v2 status:** complete - all three configs at 57,391 lines (acceptance gate passed). Same KL, same segments, same line-index pairing (0/2000 ref mismatch). The only change from v1 is the Whisper backend: a temperature-fallback ladder (0.0→1.0), `compression_ratio_threshold=2.4`, `log_prob_threshold=-1.0`, plus a repetition-loop filter in `run_asr`. These break the repetition-loop hallucinations on hard conference-call segments that v1 had no defence against. (v1 re-scored with the same code reproduces the §3 numbers exactly, so the two versions are directly comparable.)

### v1 vs v2 (keyword-bearing subset, n = 33,266)

| Metric | v1 (no guards) | v2 (guards) |
|---|---|---|
| WER `no_prompt` | 32.53% | 30.21% |
| WER `oracle` | 30.79% | 29.35% |
| WER `random` | 38.40% | 36.83% |
| **`oracle` - `no_prompt` (WER)** | **-1.74pp**, p < 0.0001 | **-0.85pp** CI[-1.06, -0.65], p < 0.0001 |
| `random` - `no_prompt` (WER) | +5.87pp, p < 0.0001 | +6.62pp CI[+6.25, +6.97], p < 0.0001 |
| K-WER `no_prompt` | 33.53% | 32.16% |
| K-WER `oracle` | 32.31% | 30.66% |
| **K-WER `oracle` - `no_prompt`** | -1.22pp CI[-2.51, +0.19], **p = 0.106 (ns)** | **-1.49pp CI[-2.01, -0.94], p < 0.0001 (significant)** |
| K-WER `random` - `no_prompt` | +9.39pp, p < 0.0001 | +9.73pp CI[+9.09, +10.40], p < 0.0001 |

**Full set, v2:** `oracle` - `no_prompt` -0.55pp CI[-0.70, -0.41] p < 0.0001; `random` - `no_prompt` +7.52pp p < 0.0001. Absolute WER (all, n=57k): `no_prompt` 38.01%, `oracle` 37.46%, `random` 45.53%.

### What the guards changed

1. **Absolute WER drops across the board** (kw-bearing: `no_prompt` -2.3pp, `oracle` -1.4pp, `random` -1.6pp; full-set `no_prompt` 40.58% → 38.01%). The guards are doing their job - catching repetition-loop hallucinations that inflated v1's error counts regardless of prompt.
2. **The total-WER oracle gain shrinks** (-1.74pp → -0.85pp), but this is expected and *not* a weakening: the guards rescue `no_prompt`'s hallucinations more than `oracle`'s, so the gap narrows. Part of v1's larger gap was a hallucination-asymmetry artifact, not pure biasing.
3. **K-WER becomes significant** (-1.22pp ns → **-1.49pp, CI entirely below zero, p < 0.0001**). This is the headline of v2 and confirms §4's prediction: once repetition loops no longer mask the keyword positions, oracle prompting produces a **statistically significant direct improvement at the keyword tokens**, not just context priming.
4. **The random control still significantly hurts** (WER +6.62pp, K-WER +9.73pp), so the correctness-vs-format conclusion is unchanged - if anything sharper.

### Verdict

v2 is the cleaner result. Removing the hallucination confound (a) confirms a smaller but solid total-WER oracle gain and (b) promotes the keyword-position effect (K-WER) from a non-significant trend to a significant effect. The core claim strengthens: **oracle keyword biasing significantly reduces errors at the keyword positions themselves**, and random keywords significantly increase them. v1's headline conclusion (correctness-driven gain, ceiling worth chasing) holds; v2 adds that the direct keyword-level benefit is real once Whisper's standard hallucination guards are on. The K-WER signal recovered exactly as §4 predicted.

## 8. Rare-KL 4-way (corrected ceiling + the trained retriever)

**Status:** complete - `no_prompt`/`oracle`/`random`/`glclap` at 57,391 lines each (outputs not included in this repository; pairing 0/2000). This is the methodology fix: the v1/v2 KL was **2,277 mostly-common words** Whisper already transcribes (auto-retuned to zipf 4.5, all lowercase, OOV excluded). The rebuilt KL is **801 genuinely-rare words** (`zipf < 3.0` incl. OOV, casing preserved, one surface form each - `keywords_earnings22_rare.json`). `random` K=10 (down from 20). `glclap` = the GigaSpeech-L-trained retriever picking keywords from the rare KL per audio (threshold 0.7, local frame-level head). Oracle selection + K-WER matching use **surface matching** (`transcript_keys`, no spaCy lemmas). `no_prompt` reused (KL-independent). Oracle proven truly-oracle offline on all 57,391 samples + a real-Whisper injection smoke; glclap smoke pre-built the embedding cache + verified retrieval injection.

Because the KL, matcher, and subset all changed, **absolute** K-WER is not comparable to §7 (rare keywords are far harder - baseline K-WER ≈ 57% vs §7's 32%); the comparable quantity is the **delta**.

### Rare-KL metrics (keyword-bearing subset, n = 9,078 = 15.8%; surface matcher; bootstrap 1000)

| Metric | no_prompt | oracle | glclap | random |
|---|---|---|---|---|
| WER (kw-bearing) | 30.56% | 29.36% | 30.18% | 34.38% |
| **K-WER** | **57.38%** | **52.52%** | **54.66%** | 56.74% |
| U-WER | 27.87% | 27.22% | 27.85% | 32.08% |
| Recall@KW | 56.4% | 61.2% | 56.7% | 53.0% |
| Precision@KW | 94.0% | 94.1% | 84.0% | 44.0% |
| **OOV Recall** (z=0, n=1381) | **16.4%** | **30.0%** | **19.1%** | 16.6% |
| OOV K-WER | 15.44% | 13.14% | 14.30% | 14.56% |

### Paired deltas vs no_prompt (keyword-bearing; negative = better)

| Delta | WER | K-WER | U-WER |
|---|---|---|---|
| **`oracle` - `no_prompt`** | **-1.20pp** p<1e-4 | **-4.87pp** p<1e-4 | -0.64pp p=0.002 |
| **`glclap` - `no_prompt`** | **-0.38pp** CI[-0.72,-0.06] p=0.018 | **-2.75pp** CI[-3.87,-1.68] p<1e-4 | -0.02pp **ns** |
| `random` - `no_prompt` | +3.83pp p<1e-4 | -0.64pp **ns** | +4.23pp p<1e-4 |

**Distance to ceiling:** `oracle` - `glclap` WER -0.82pp, K-WER -2.12pp (both SIG) → **glclap recovers 31.9% of the oracle WER gain** (kw-bearing). glclap retrieval vs oracle keywords: **Recall 20.1%, Precision 13.6%, F1 14.9%** (~1.6 kw/seg). Full set: `glclap` - `no_prompt` +0.04pp (ns); `oracle` -0.22pp; `random` +10.25pp.

### What the rare KL changed

1. **Oracle K-WER effect tripled** vs §7 (-1.49pp common KL → -4.87pp rare KL) + **OOV recall ≈ doubles** (16.4→30.0%). Targeting genuinely-rare words restored the true ceiling.
2. **glclap (the trained retriever) now significantly helps - reversing v1.** K-WER -2.75pp (p<1e-4), WER -0.38pp (p=0.018), recovering **31.9%** of the oracle ceiling vs **1.8%** on the v1 common-word KL. On rare words, glclap's modest retrieval (R 20%, P 14%) fixes errors that matter, while its rare false positives don't hurt (U-WER ns) - the over-prompting penalty that sank v1 flipped favorable.
3. **Overall WER moves <0.5pp for any method** - rare words are inherently rare (15.8% of segments). The decision-relevant metric is **K-WER / Recall on the keyword-bearing subset**.
4. **Soft-prompt ceiling:** even the oracle leaves K-WER 52.5% / OOV recall 30%. `initial_prompt` is a hint, not hard injection - bounds any retriever on rare/OOV terms.
5. **`random` (K=10) still hurts** (WER +3.83pp; Precision@KW 94→44%) - the control confirms the oracle/glclap gains are correctness-driven.

### Verdict

On the methodologically-correct rare KL, **keyword prompting works and a trained retriever adds real value**: oracle is a strong K-WER ceiling, and glclap recovers ~1/3 of it significantly (the v1 "glclap = no_prompt" was a common-word-KL artifact). Two levers remain: **retrieval precision** (13.6% → toward oracle) and the **soft-prompt mechanism's OOV cap** (~30% even at oracle). Deliverable notebook: `notebooks/keyword_prompt_4way.ipynb`. Summary of all headline metrics: `docs/eval-results.md`.
