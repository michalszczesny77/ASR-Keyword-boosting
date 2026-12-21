# Future Experiments

Experiments to run on top of the reproduced GLCLAP base model. Each entry includes a short motivation and the expected outcome. Grouped by category.

---

## 1. Training & Loss Modifications

### 1.1. Hard Negative Sampling (inspired by BR-ASR)

- **Motivation:** GLCLAP uses random in-batch negatives, which are typically easy to distinguish. Hard negatives (phonetically similar words) should force the model to learn finer-grained distinctions.
- **Expected outcome:** Improved retrieval accuracy, especially for homophones and phonetically close keywords.

### 1.2. Loss Weighting Coefficient

- **Motivation:** The paper uses `L = L_g + L_l` with equal weights. Introducing a tunable coefficient `λ` in `L = L_g + λ * L_l` may shift the balance between global and local learning.
- **Expected outcome:** Identify whether an optimal `λ` exists that improves retrieval or WER.

---

## 2. Data Augmentation Strategies

### 2.1. Domain-Aware Subtext Selection

- **Motivation:** GLCLAP extracts subtexts randomly. Selecting subtexts more likely to be real keywords (e.g. via NER or a domain dictionary) may produce a stronger training signal for biasing.
- **Expected outcome:** Better retrieval accuracy on in-domain keywords compared to random subtext extraction.

### 2.2. Subtext Length Distribution

- **Motivation:** The length of randomly extracted subtexts is not specified in the paper. There may be an optimal distribution (e.g. favoring 1-3 word spans).
- **Expected outcome:** Identify whether a specific length distribution improves retrieval, especially for short entity-like keywords.

---

## 3. Linguistic & Domain Generalization

### 3.1. Inflected Languages (e.g. Polish)

- **Motivation:** GLCLAP and BR-ASR are evaluated on English and Chinese, which have limited inflection. Languages like Polish have rich morphology where a single lemma has many surface forms.
- **Expected outcome:** Characterize how GLCLAP performs on inflected languages and identify failure modes.

### 3.2. Morphology-Aware Keyword List

- **Motivation:** For inflected languages, a keyword list based on lemmas (or augmented with all inflected forms) may improve matching.
- **Expected outcome:** Improved retrieval and WER for inflected languages compared to lemma-only or surface-form-only baselines.

### 3.3. Medical Domain Performance

- **Motivation:** Medical terminology is rare in general ASR pretraining and has specific morphological patterns (Greek/Latin roots, compound terms). GLCLAP's behavior here is unknown.
- **Expected outcome:** Assess whether GLCLAP generalizes to specialized domains or requires domain-specific adaptation.

### 3.4. Multi-Language Biasing

- **Motivation:** What happens when the keyword list is in a different language than the audio (e.g. English audio with Polish medical keywords)? This is a realistic scenario in multilingual clinical settings.
- **Expected outcome:** Understand cross-lingual biasing behavior and identify cases where it fails.

---

## 4. Scaling & Efficiency

### 4.1. Large Keyword List Scalability

- **Motivation:** GLCLAP is tested on keyword lists of a few hundred to a few thousand entries. BR-ASR pushes this to 200k. Expect GLCLAP to degrade at scale due to lack of fine-grained retrieval mechanisms.
- **Expected outcome:** Quantify GLCLAP's degradation curve as the keyword base grows. A large drop would justify a dedicated extension (potentially via FAISS integration, as in BR-ASR).

---

## 5. Architectural Extensions

### 5.1. Hierarchical or Attention-Based Pooling for Long-Form Audio

- **Motivation:** The paper evaluates on short queries (3-10s). For longer audio (lectures, clinical interviews), a single max-pooling step may become noisy. Hierarchical or attention-based pooling could preserve local matches while scaling to longer inputs.
- **Expected outcome:** Improved retrieval stability on long-form audio, with graceful scaling in sequence length.

