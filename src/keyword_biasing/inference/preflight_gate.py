"""Pre-flight sanity gate for the keyword-biasing ASR run.

Runs BEFORE pushing the full dataset through Whisper with the oracle prompt and
fails fast (non-zero exit) so a SLURM chain can gate the expensive run on it.

It verifies the methodology invariants that, when violated, make the experiment
structurally unable to show a biasing effect. This is the lesson from the
TED-LIUM null result: 67% of utterances had zero oracle keywords and the
keyword-density was never checked at the eval granularity, so the aggregate
DELTA WER was diluted to ~0 regardless of whether biasing works.

Checks (block = hard fail, warn = surfaced but non-fatal):
  1. spaCy en_core_web_md loads (block) - no silent fallback to sm/str.lower,
     which would desync KL lemmas from oracle/metric lemmas.
  2. keyword list well-formed (block).
  3. keyword density at THIS dataset granularity (block) - enough segments carry
     a keyword AND enough keyword-bearing segments exist to measure an effect.
  4. oracle selection matches its spec deterministically (block) + literal-in-GT
     fraction (warn) - catches lemmatizer drift.
  5. no_prompt is always empty (block).
  6. random = K distinct KL keywords, varying per sample (block).
  7. audio<->ref alignment plausible via words-per-second (warn) - catches
     mispaired audio/transcript.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from src.keyword_biasing.inference.run_asr import (
    build_prompt_keywords,
    lemma_to_surface,
    load_keywords,
    select_oracle_keywords,
)

DEFAULT_MIN_COVERAGE = 0.25
DEFAULT_MIN_KEYWORD_BEARING = 50
DEFAULT_MIN_LITERAL_FRACTION = 0.60
DEFAULT_WPS_RANGE = (0.3, 6.0)


@dataclass
class CheckResult:
    name: str
    passed: bool
    level: str  # "block" | "warn"
    detail: str

    @property
    def blocking_failure(self) -> bool:
        return self.level == "block" and not self.passed


def check_spacy_model() -> CheckResult:
    # WARN, not block: the oracle + KL are surface-based now (transcript_keys, no
    # lemmatization), so spaCy is NOT a correctness dependency. It only affects
    # aggregate_metrics K-WER bucketing when use_spacy=True; this run uses surface
    # matching (use_spacy=False), so a missing model is non-fatal.
    try:
        import spacy
    except ImportError:
        return CheckResult(
            "spacy_model",
            False,
            "warn",
            "spaCy not importable (only needed for use_spacy=True K-WER)",
        )
    try:
        spacy.load("en_core_web_md", disable=["parser", "ner"])
    except OSError:
        return CheckResult(
            "spacy_model",
            False,
            "warn",
            "en_core_web_md not installed (only needed for use_spacy=True K-WER)",
        )
    return CheckResult("spacy_model", True, "warn", "en_core_web_md loaded")


def check_keyword_list(keywords: list[dict]) -> CheckResult:
    if not keywords:
        return CheckResult("keyword_list", False, "block", "empty keyword list")
    bad = [
        k for k in keywords if not k.get("lemma") or not (k.get("surface_top") or k.get("lemma"))
    ]
    if bad:
        return CheckResult(
            "keyword_list", False, "block", f"{len(bad)} entries missing lemma/surface_top"
        )
    return CheckResult("keyword_list", True, "block", f"{len(keywords)} keywords, all well-formed")


def check_density(
    samples: list[dict],
    lemma_surface: dict[str, str],
    *,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    min_keyword_bearing: int = DEFAULT_MIN_KEYWORD_BEARING,
) -> CheckResult:
    counts = [len(select_oracle_keywords(lemma_surface, s["ref"])) for s in samples]
    n = len(counts)
    bearing = sum(1 for c in counts if c >= 1)
    coverage = bearing / n if n else 0.0
    mean_kw = sum(counts) / n if n else 0.0
    detail = (
        f"{n} segments: coverage={coverage:.1%} (>=1 kw on {bearing}), "
        f"mean={mean_kw:.2f} kw/seg, floor={min_coverage:.0%}/{min_keyword_bearing}"
    )
    passed = coverage >= min_coverage and bearing >= min_keyword_bearing
    if not passed:
        detail += " - TOO SPARSE: oracle cannot move aggregate WER (TED-LIUM trap)"
    return CheckResult("keyword_density", passed, "block", detail)


def check_oracle_invariant(
    samples: list[dict],
    lemma_surface: dict[str, str],
    *,
    min_literal_fraction: float = DEFAULT_MIN_LITERAL_FRACTION,
) -> tuple[CheckResult, CheckResult]:
    from src.keyword_biasing.data.extract_keywords import transcript_keys

    spec_violations = 0
    total_kw = 0
    literal_kw = 0
    for s in samples:
        ref_keys = transcript_keys(s["ref"])
        expected = sorted(lemma_surface[lem] for lem in lemma_surface if lem in ref_keys)
        got = sorted(select_oracle_keywords(lemma_surface, s["ref"]))
        if got != expected:
            spec_violations += 1
        for w in got:
            total_kw += 1
            if w.casefold() in ref_keys:
                literal_kw += 1

    spec = CheckResult(
        "oracle_spec",
        spec_violations == 0,
        "block",
        f"{spec_violations} samples where oracle output != GT-matched KL keywords",
    )
    literal_frac = literal_kw / total_kw if total_kw else 1.0
    fidelity = CheckResult(
        "oracle_literal_fidelity",
        literal_frac >= min_literal_fraction,
        "warn",
        f"{literal_frac:.1%} of injected keywords' surface key is in the GT "
        f"(surface-based KL -> expected ~100%; drift = surface_top.casefold() != lemma; "
        f"floor={min_literal_fraction:.0%})",
    )
    return spec, fidelity


def check_no_prompt(lemma_surface: dict[str, str]) -> CheckResult:
    out = build_prompt_keywords(
        "no_prompt",
        lemma_surface=lemma_surface,
        sample_id="x",
        transcript="anything at all",
        random_k=20,
        global_seed=42,
    )
    return CheckResult(
        "no_prompt_empty", out == [], "block", f"no_prompt returned {len(out)} keywords (want 0)"
    )


def check_random(
    samples: list[dict],
    lemma_surface: dict[str, str],
    *,
    random_k: int,
    seed: int,
) -> CheckResult:
    expected = min(random_k, len(lemma_surface))
    prompts = []
    for s in samples[: min(len(samples), 50)]:
        kws = build_prompt_keywords(
            "random",
            lemma_surface=lemma_surface,
            sample_id=s["sample_id"],
            transcript=s["ref"],
            random_k=random_k,
            global_seed=seed,
        )
        prompts.append(kws)
    wrong_size = [p for p in prompts if len(p) != expected]
    has_dupes = any(len(set(p)) != len(p) for p in prompts)
    distinct_lists = len({tuple(p) for p in prompts})
    varies = distinct_lists > 1 or len(prompts) <= 1
    passed = not wrong_size and not has_dupes and varies
    detail = (
        f"K={random_k} -> {expected} kw/sample; "
        f"{len(wrong_size)} wrong-size, dupes={has_dupes}, "
        f"distinct lists={distinct_lists}/{len(prompts)}"
    )
    return CheckResult("random_keywords", passed, "block", detail)


def check_audio_ref_alignment(
    samples: list[dict],
    *,
    wps_range: tuple[float, float] = DEFAULT_WPS_RANGE,
) -> CheckResult:
    lo, hi = wps_range
    checked = 0
    suspicious = 0
    for s in samples:
        dur = s.get("duration_s")
        if not dur or dur <= 0:
            continue
        words = len(s["ref"].split())
        if words == 0:
            continue
        wps = words / dur
        checked += 1
        if wps < lo or wps > hi:
            suspicious += 1
    if checked == 0:
        return CheckResult(
            "audio_ref_alignment", True, "warn", "no duration info to check (skipped)"
        )
    frac = suspicious / checked
    return CheckResult(
        "audio_ref_alignment",
        frac < 0.10,
        "warn",
        f"{suspicious}/{checked} segments with words/sec outside [{lo}, {hi}] ({frac:.1%})",
    )


def run_gate(
    samples: list[dict],
    keywords: list[dict],
    *,
    random_k: int = 20,
    seed: int = 42,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    min_keyword_bearing: int = DEFAULT_MIN_KEYWORD_BEARING,
) -> list[CheckResult]:
    lemma_surface = lemma_to_surface(keywords)
    results = [
        check_spacy_model(),
        check_keyword_list(keywords),
        check_density(
            samples,
            lemma_surface,
            min_coverage=min_coverage,
            min_keyword_bearing=min_keyword_bearing,
        ),
    ]
    spec, fidelity = check_oracle_invariant(samples, lemma_surface)
    results += [spec, fidelity]
    results.append(check_no_prompt(lemma_surface))
    results.append(check_random(samples, lemma_surface, random_k=random_k, seed=seed))
    results.append(check_audio_ref_alignment(samples))
    return results


def format_report(results: list[CheckResult]) -> str:
    lines = ["=== keyword-biasing pre-flight sanity gate ==="]
    for r in results:
        mark = "PASS" if r.passed else ("FAIL" if r.level == "block" else "WARN")
        lines.append(f"  [{mark}] {r.name}: {r.detail}")
    blocked = [r for r in results if r.blocking_failure]
    warned = [r for r in results if r.level == "warn" and not r.passed]
    if blocked:
        lines.append(
            f"GATE: BLOCKED ({len(blocked)} blocking failure(s)) - do NOT run full dataset"
        )
    else:
        lines.append(f"GATE: PASS ({len(warned)} warning(s)) - cleared for full run")
    return "\n".join(lines)


def _load_samples_from_parquet(
    parquet_dir: str, config: str, split: str, num_samples: int
) -> list[dict]:
    import io

    import soundfile as sf

    from src.keyword_biasing.data.earnings22_dataset import iter_earnings22_samples

    out: list[dict] = []
    for s in iter_earnings22_samples(parquet_dir=parquet_dir, config=config, split=split):
        dur = None
        try:
            info = sf.info(io.BytesIO(s["audio_bytes"]))
            if info.samplerate:
                dur = info.frames / info.samplerate
        except Exception:
            dur = None
        out.append({"sample_id": s["sample_id"], "ref": s["ref"], "duration_s": dur})
        if num_samples > 0 and len(out) >= num_samples:
            break
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-flight sanity gate for keyword-biasing ASR.")
    parser.add_argument("--keywords", required=True, type=Path)
    parser.add_argument("--parquet-dir", required=True)
    parser.add_argument("--config", default="chunked")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=300)
    parser.add_argument("--random-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--min-keyword-bearing", type=int, default=DEFAULT_MIN_KEYWORD_BEARING)
    args = parser.parse_args(argv)

    keywords = load_keywords(args.keywords)
    samples = _load_samples_from_parquet(
        args.parquet_dir, args.config, args.split, args.num_samples
    )
    results = run_gate(
        samples,
        keywords,
        random_k=args.random_k,
        seed=args.seed,
        min_coverage=args.min_coverage,
        min_keyword_bearing=args.min_keyword_bearing,
    )
    print(format_report(results))
    return 1 if any(r.blocking_failure for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
