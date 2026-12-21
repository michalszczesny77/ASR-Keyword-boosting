"""WER, K-WER, U-WER, Recall@KW, Precision@KW computation.

Alignment uses `jiwer.process_words` (Levenshtein on word tokens). Per the
section 8:

  - Each reference word is bucketed as keyword if its lemma is in the KL,
    else non-keyword.
  - Substitutions and deletions are attributed to the reference word's bucket.
  - Insertions have no ref anchor; the convention here is to attribute each
    insertion to the FOLLOWING reference word's bucket (keyword if the next
    ref word is in the KL, else non-keyword). Trailing insertions after the
    last ref word are attributed to the non-keyword bucket.

Reference/hypothesis are cleaned (TED-LIUM markers, brackets, whitespace
collapse, lowercase) before tokenization - matching `extract_keywords._clean_text`.

jiwer is NOT in requirements.txt - see `requirements_keyword_biasing.txt`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

INSTALL_HINT = "install with: pip install -r requirements_keyword_biasing.txt"


_TED_MARKERS_PATTERN = re.compile(r"<unk>|\(\([^)]*\)\)|\{[^}]*\}|\[[^\]]*\]")
_TED_NOISE_TAGS_PATTERN = re.compile(
    r"<noise>|<laugh>|<cough>|<music>|<other>|<sil>|<silence>|<breath>|<unk>",
    re.IGNORECASE,
)
_WHITESPACE_PATTERN = re.compile(r"\s+")
# Strip punctuation EXCEPT apostrophes. Apostrophes belong inside contractions
# ("don't", "we'll") which both REF and HYP commonly produce as single tokens
# on most datasets (Earnings-22, AMI, LibriSpeech etc.). Stripping them would
# split "don't" -> "don t" = 2 tokens vs ref "don't" = 1, inflating WER
# asymmetrically. TED-LIUM 3 historically separated "someone 's" so strip-all
# coincidentally worked there but generalises poorly. Without this strip,
# configs that suppress non-apostrophe punctuation (e.g. lowercase random
# prompt) gain artificial WER advantage over default-formatted ASR output.
_PUNCT_PATTERN = re.compile(r"[^\w\s']")


def _require_jiwer():
    try:
        import jiwer
    except ImportError as exc:
        raise RuntimeError(f"jiwer not installed - {INSTALL_HINT}") from exc
    return jiwer


def _clean_text(text: str) -> str:
    """Strip TED-LIUM markup + punctuation before WER/K-WER tokenization.

    Mirrors `extract_keywords._clean_text` so ref and hyp are normalized the
    same way the KL was built. Punct stripping is critical: TED-LIUM refs are
    lowercase no-punct; Whisper hyps may be capitalized + punctuated depending
    on `initial_prompt` formatting. Without stripping, configs differ in WER
    purely by formatting artifact rather than transcription quality.
    """
    if text is None:
        return ""
    text = text.lower()
    text = _TED_MARKERS_PATTERN.sub(" ", text)
    text = _TED_NOISE_TAGS_PATTERN.sub(" ", text)
    text = _PUNCT_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def _normalize_words(text: str) -> list[str]:
    return _clean_text(text).split()


_DEFAULT_LEMMATIZER_CACHE: dict[str, Any] = {}


def _default_lemmatizer() -> Callable[[str], str]:
    """Lazy spaCy-backed lemmatizer for K-WER bucketing.

    Cached per-process. Falls back to `str.lower` if spaCy or an English model
    is unavailable. For high-throughput aggregation, callers should build their
    own cached lemmatizer once and pass it in to avoid repeated lookups.
    """
    if "fn" in _DEFAULT_LEMMATIZER_CACHE:
        return _DEFAULT_LEMMATIZER_CACHE["fn"]
    try:
        import spacy
    except ImportError:
        _DEFAULT_LEMMATIZER_CACHE["fn"] = str.lower
        return str.lower
    nlp = None
    for name in ("en_core_web_md", "en_core_web_sm"):
        try:
            nlp = spacy.load(name, disable=["parser", "ner"])
            break
        except OSError:
            continue
    if nlp is None:
        _DEFAULT_LEMMATIZER_CACHE["fn"] = str.lower
        return str.lower

    word_cache: dict[str, str] = {}

    def _lemmatize(word: str) -> str:
        key = word.lower()
        hit = word_cache.get(key)
        if hit is not None:
            return hit
        doc = nlp(key)
        lemma = doc[0].lemma_.lower() if len(doc) > 0 else key
        word_cache[key] = lemma
        return lemma

    _DEFAULT_LEMMATIZER_CACHE["fn"] = _lemmatize
    return _lemmatize


def compute_wer(ref: str, hyp: str) -> float:
    jiwer = _require_jiwer()
    ref_words = _normalize_words(ref)
    hyp_words = _normalize_words(hyp)
    if not ref_words:
        return 0.0 if not hyp_words else float("inf")
    result = jiwer.process_words([" ".join(ref_words)], [" ".join(hyp_words)])
    return float(result.wer)


def compute_kwer_uwer(
    ref: str,
    hyp: str,
    keyword_lemmas: Iterable[str],
    lemmatize_fn: Callable[[str], str] | None = None,
) -> dict:
    jiwer = _require_jiwer()
    if lemmatize_fn is None:
        lemmatize_fn = _default_lemmatizer()
    keyword_set = {lemmatize_fn(w) for w in keyword_lemmas}

    ref_words = _normalize_words(ref)
    hyp_words = _normalize_words(hyp)

    ref_is_kw = [lemmatize_fn(w) in keyword_set for w in ref_words]
    n_kw = sum(ref_is_kw)
    n_u = len(ref_words) - n_kw

    if not ref_words:
        return {
            "wer": 0.0 if not hyp_words else float("inf"),
            "kwer": 0.0,
            "uwer": 0.0,
            "n_kw_ref": 0,
            "n_u_ref": 0,
            "recall_kw": 0.0,
            "precision_kw": 0.0,
            "n_kw_hyp": sum(1 for w in hyp_words if lemmatize_fn(w) in keyword_set),
            "n_kw_correct": 0,
        }

    result = jiwer.process_words([" ".join(ref_words)], [" ".join(hyp_words)])
    wer = float(result.wer)

    alignments = result.alignments[0]

    kw_errors = 0
    u_errors = 0

    for chunk in alignments:
        op = chunk.type
        ref_start = chunk.ref_start_idx
        ref_end = chunk.ref_end_idx
        if op == "equal":
            continue
        if op in ("substitute", "delete"):
            for i in range(ref_start, ref_end):
                if ref_is_kw[i]:
                    kw_errors += 1
                else:
                    u_errors += 1
        elif op == "insert":
            anchor_is_kw = ref_is_kw[ref_start] if ref_start < len(ref_is_kw) else False
            span = chunk.hyp_end_idx - chunk.hyp_start_idx
            if anchor_is_kw:
                kw_errors += span
            else:
                u_errors += span

    kwer = kw_errors / n_kw if n_kw > 0 else 0.0
    uwer = u_errors / n_u if n_u > 0 else 0.0

    kw_ref_lemmas = [
        lemmatize_fn(w) for w, is_kw in zip(ref_words, ref_is_kw, strict=False) if is_kw
    ]
    hyp_lemmas = [lemmatize_fn(w) for w in hyp_words]
    hyp_kw_lemmas = [lem for lem in hyp_lemmas if lem in keyword_set]

    ref_kw_multiset: dict[str, int] = {}
    for lem in kw_ref_lemmas:
        ref_kw_multiset[lem] = ref_kw_multiset.get(lem, 0) + 1
    hyp_kw_multiset: dict[str, int] = {}
    for lem in hyp_kw_lemmas:
        hyp_kw_multiset[lem] = hyp_kw_multiset.get(lem, 0) + 1

    n_kw_correct = sum(
        min(ref_kw_multiset.get(lem, 0), hyp_kw_multiset.get(lem, 0)) for lem in ref_kw_multiset
    )
    recall_kw = n_kw_correct / n_kw if n_kw > 0 else 0.0
    precision_kw = n_kw_correct / len(hyp_kw_lemmas) if hyp_kw_lemmas else 0.0

    return {
        "wer": wer,
        "kwer": kwer,
        "uwer": uwer,
        "n_kw_ref": n_kw,
        "n_u_ref": n_u,
        "n_kw_hyp": len(hyp_kw_lemmas),
        "n_kw_correct": n_kw_correct,
        "recall_kw": recall_kw,
        "precision_kw": precision_kw,
    }
