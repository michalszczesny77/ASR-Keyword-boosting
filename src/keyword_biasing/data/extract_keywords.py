"""Keyword list (KL) extraction for ASR keyword biasing.

Builds a domain keyword list from reference transcripts by keeping only
GENUINELY RARE words - those Whisper does not already transcribe reliably.
A word is kept iff its general-English frequency (wordfreq zipf) is below
`rarity_zipf` (OOV words have zipf 0.0 and are always kept - they are the
company / product / people names and niche jargon biasing helps most), it
occurs at least `min_count` times in the corpus, and it survives basic cleanup
(min length, not pure-numeric, not a leaked transcription annotation).

Casing is PRESERVED: `surface_top` is the dominant cased surface form - this is
what gets injected into the Whisper prompt (e.g. "EBITDA", "Vodafone", "CapEx").
`lemma` is the casefolded key; downstream K-WER / recall matching is
case-insensitive (it lowercases both sides), so matching is unaffected while the
prompt keeps proper-noun / acronym casing. One entry per distinct word
(casefold + possessive-stripped); no lemmatization, no POS/NER.

`clean_transcript` is the shared lowercasing / marker-stripping normalizer used
by run_asr / preflight / compute_metrics for case-insensitive matching - it is
deliberately separate from the case-preserving KL tokenizer (`normalize_token`).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import string
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

DEFAULT_CONFIG = {
    "rarity_zipf": 3.0,
    "min_count": 5,
    "min_word_length": 2,
    "lang": "en",
}

# Transcription annotations that leak into refs as bare (un-bracketed) words and
# would otherwise dominate the rare bands - e.g. "inaudible" appears ~4671x.
ANNOTATION_ARTIFACTS = frozenset({"inaudible", "crosstalk", "unintelligible"})

# Earnings-22 ref garble / near-duplicate surfaces excluded after manual review:
# non-word typos of EBITDA, run-together tokens (RMB+1), a garbled unit, and the
# second spelling of a currency / product already in the list (reais, złoty,
# 3DEXPERIENCE, OLED kept). "cetera" is "et cetera" residue, not a keyword.
CORPUS_NOISE = frozenset(
    {
        "cetera",
        "ebda",
        "ebida",
        "ebidta",
        "reals",
        "zloty",
        "3dx",
        "oled.ex",
        "megawats",
        "rmb1",
        "kboepds",
    }
)

_TED_MARKERS_PATTERN = re.compile(r"<unk>|\(\([^)]*\)\)|\{[^}]*\}|\[[^\]]*\]")
_ANGLE_TAG_PATTERN = re.compile(r"<[^>]*>")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_PURE_NUMERIC_PATTERN = re.compile(r"^[\d.,]+$")
_STRIP_CHARS = string.punctuation + "‘’“”«»…"


def clean_transcript(text: str) -> str:
    """Lowercase + strip markers. Shared matching normalizer (NOT the KL tokenizer)."""
    text = text.lower()
    text = _TED_MARKERS_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def _require_wordfreq():
    try:
        from wordfreq import zipf_frequency
    except ImportError as exc:
        raise RuntimeError("wordfreq not installed - pip install wordfreq") from exc
    return zipf_frequency


def normalize_token(raw: str) -> str | None:
    """Case-preserving surface normalization for KL tokenization.

    Strips surrounding punctuation / quotes and a trailing possessive ('s / ').
    Returns the cleaned surface, or None if it has no alphabetic character.
    """
    tok = raw.strip(_STRIP_CHARS)
    for suf in ("'s", "’s"):
        if tok.endswith(suf):
            tok = tok[: -len(suf)]
            break
    else:
        tok = tok.rstrip("'’")
    tok = tok.strip(_STRIP_CHARS)
    if not tok or not any(c.isalpha() for c in tok):
        return None
    return tok


def _token_keys(text: str):
    """Yield (surface, casefold_key) for each KL token in a transcript."""
    text = _ANGLE_TAG_PATTERN.sub(" ", text)
    for raw in text.split():
        surface = normalize_token(raw)
        if surface is not None:
            yield surface, surface.casefold()


def transcript_keys(text: str) -> set[str]:
    """Casefolded KL-match keys for a transcript - the single source of truth.

    Used both to build the KL (per-transcript word set) and to match KL keys
    against a transcript (oracle selection, K-WER bucketing). Keeping it shared
    guarantees KL `lemma` keys line up with transcript tokens: angle-tag strip,
    whitespace split, `normalize_token`, casefold. No lemmatization - the KL is
    surface-based (one form per word), so matching must be too.
    """
    return {key for _surface, key in _token_keys(text)}


def build_keyword_list(
    transcripts: Iterable[tuple[str, str]],
    config: dict | None = None,
) -> dict:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    zipf_frequency = _require_wordfreq()

    surfaces: dict[str, Counter] = defaultdict(Counter)
    counts: Counter = Counter()
    transcript_key_sets: list[set[str]] = []
    for _uid, text in transcripts:
        seen: set[str] = set()
        for surface, key in _token_keys(text):
            counts[key] += 1
            surfaces[key][surface] += 1
            seen.add(key)
        transcript_key_sets.append(seen)

    rarity = float(cfg["rarity_zipf"])
    min_count = int(cfg["min_count"])
    min_len = int(cfg["min_word_length"])
    lang = cfg["lang"]

    keywords: list[dict] = []
    full_dump: list[dict] = []
    for key, count in counts.items():
        zipf = float(zipf_frequency(key, lang))
        surface_top = surfaces[key].most_common(1)[0][0]
        if count < min_count:
            reason = "min_count"
        elif len(key) < min_len:
            reason = "min_length"
        elif _PURE_NUMERIC_PATTERN.match(key):
            reason = "numeric"
        elif key in ANNOTATION_ARTIFACTS:
            reason = "artifact"
        elif key in CORPUS_NOISE:
            reason = "noise"
        elif zipf >= rarity:
            reason = "common"
        else:
            reason = ""
        entry = {
            "lemma": key,
            "surface_top": surface_top,
            "zipf": zipf,
            "local_count": count,
            "score": float(count),
        }
        full_dump.append({**entry, "kept": reason == "", "drop_reason": reason})
        if reason == "":
            keywords.append(entry)

    keywords.sort(key=lambda r: (-r["score"], r["zipf"], r["lemma"]))
    full_dump.sort(key=lambda r: (-r["score"], r["zipf"], r["lemma"]))

    kept_keys = {r["lemma"] for r in keywords}
    n_with_kw = sum(1 for keys in transcript_key_sets if keys & kept_keys)
    n_tx = len(transcript_key_sets)
    return {
        "keywords": keywords,
        "full_dump": full_dump,
        "n_transcripts": n_tx,
        "n_transcripts_with_keyword": n_with_kw,
        "n_keywords": len(keywords),
        "coverage": n_with_kw / max(1, n_tx),
        "config": cfg,
    }


def load_transcripts_jsonl(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pairs.append((str(row["utterance_id"]), str(row["transcript"])))
    return pairs


def load_transcripts_asr_jsonl(path: Path) -> list[tuple[str, str]]:
    """Load (sample_id, ref) pairs from an ASR-run output JSONL.

    The per-sample ASR outputs (`asr_whisper_*_earnings22.jsonl`) carry the full
    reference transcripts with original casing - the canonical KL source when the
    HF parquet mirror is unavailable.
    """
    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ref = str(row.get("ref", "")).strip()
            if not ref:
                continue
            sid = str(row.get("sample_id") or row.get("id") or f"asr_{index}")
            pairs.append((sid, ref))
    return pairs


def load_transcripts_earnings22(
    hf_path: str = "distil-whisper/earnings22",
    split: str = "test",
    cache_dir: str | None = None,
    config: str | None = "chunked",
    parquet_dir: str | None = None,
) -> list[tuple[str, str]]:
    """Load (sample_id, transcript) pairs from the Earnings-22 HF dataset.

    The parquet mirror `distil-whisper/earnings22` only exposes a `test` split,
    so KL extraction runs on `test`. Earnings-22 has no LM-train split anyway -
    119h is treated as a single in-domain corpus.
    """
    from src.keyword_biasing.data.earnings22_dataset import load_earnings22_dataset

    ds = load_earnings22_dataset(
        hf_path=hf_path,
        split=split,
        cache_dir=cache_dir,
        config=config,
        parquet_dir=parquet_dir,
    )
    pairs: list[tuple[str, str]] = []
    for index, row in enumerate(ds):
        ref = (
            row.get("transcription")
            or row.get("transcript")
            or row.get("text")
            or row.get("sentence")
            or ""
        )
        ref_stripped = str(ref).strip()
        if not ref_stripped or ref_stripped.lower() == "ignore_time_segment_in_scoring":
            continue
        sid = (
            row.get("file_id")
            or row.get("segment_id")
            or row.get("id")
            or row.get("utterance_id")
            or row.get("file")
            or f"earnings22_{index}"
        )
        pairs.append((str(sid), ref_stripped))
    return pairs


def write_keywords_json(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "keywords": result["keywords"],
        "coverage": result["coverage"],
        "n_transcripts": result["n_transcripts"],
        "n_transcripts_with_keyword": result["n_transcripts_with_keyword"],
        "n_keywords": result["n_keywords"],
        "config": result["config"],
    }
    path.write_text(json.dumps(payload, indent=2))


def write_full_dump_csv(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["surface_top", "lemma", "zipf", "local_count", "score", "kept", "drop_reason"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result["full_dump"]:
            writer.writerow({k: row[k] for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a rare-word keyword list from transcripts."
    )
    parser.add_argument(
        "--dataset",
        choices=("jsonl", "asr_jsonl", "earnings22"),
        default="asr_jsonl",
        help="Transcript source. jsonl: utterance_id+transcript. asr_jsonl: sample_id+ref. earnings22: HF dataset.",
    )
    parser.add_argument("--transcripts", default=None, help="JSONL path (jsonl / asr_jsonl).")
    parser.add_argument("--earnings22-hf-path", default="distil-whisper/earnings22")
    parser.add_argument("--earnings22-split", default="test")
    parser.add_argument("--earnings22-config", default="chunked")
    parser.add_argument("--earnings22-cache-dir", default=None)
    parser.add_argument("--earnings22-parquet-dir", default=None)
    parser.add_argument("--output", help="Shortcut: writes both .json and .csv next to this path.")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--rarity-zipf", type=float, default=DEFAULT_CONFIG["rarity_zipf"])
    parser.add_argument("--min-count", type=int, default=DEFAULT_CONFIG["min_count"])
    args = parser.parse_args()

    if args.output and not (args.output_json or args.output_csv):
        out_base = Path(args.output)
        if out_base.suffix == ".json":
            args.output_json = str(out_base)
            args.output_csv = str(out_base.with_suffix(".csv"))
        else:
            args.output_json = str(out_base.with_suffix(".json"))
            args.output_csv = str(out_base.with_suffix(".csv"))

    if not args.output_json or not args.output_csv:
        parser.error("must provide --output (or both --output-json and --output-csv).")

    if args.dataset in ("jsonl", "asr_jsonl"):
        if not args.transcripts:
            parser.error(f"--dataset={args.dataset} requires --transcripts.")
        loader = load_transcripts_jsonl if args.dataset == "jsonl" else load_transcripts_asr_jsonl
        transcripts = loader(Path(args.transcripts))
    else:
        transcripts = load_transcripts_earnings22(
            hf_path=args.earnings22_hf_path,
            split=args.earnings22_split,
            cache_dir=args.earnings22_cache_dir,
            config=args.earnings22_config,
            parquet_dir=args.earnings22_parquet_dir,
        )

    result = build_keyword_list(
        transcripts,
        config={"rarity_zipf": args.rarity_zipf, "min_count": args.min_count},
    )
    write_keywords_json(result, Path(args.output_json))
    write_full_dump_csv(result, Path(args.output_csv))

    print(f"n_keywords                : {result['n_keywords']}")
    print(f"n_transcripts             : {result['n_transcripts']}")
    print(f"with keyword              : {result['n_transcripts_with_keyword']}")
    print(f"coverage                  : {result['coverage']:.4f}")
    print(
        f"rarity_zipf / min_count   : {result['config']['rarity_zipf']} / {result['config']['min_count']}"
    )


if __name__ == "__main__":
    main()
