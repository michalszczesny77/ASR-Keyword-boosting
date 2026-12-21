"""Smoke + regression tests for the rare-word KL extraction module."""

from __future__ import annotations

import importlib.util

import pytest

from src.keyword_biasing.data import extract_keywords as ek

WORDFREQ_AVAILABLE = importlib.util.find_spec("wordfreq") is not None
needs_wordfreq = pytest.mark.skipif(not WORDFREQ_AVAILABLE, reason="needs wordfreq")


def test_module_api() -> None:
    for name in ("build_keyword_list", "normalize_token", "clean_transcript", "DEFAULT_CONFIG"):
        assert hasattr(ek, name), name


def test_default_config_is_rare_word() -> None:
    cfg = ek.DEFAULT_CONFIG
    assert cfg["rarity_zipf"] == 3.0
    assert cfg["min_count"] == 5


def test_clean_transcript_strips_markers_and_lowercases() -> None:
    cleaned = ek.clean_transcript("the PATIENT said <unk> (( cough )) {breath} [noise] Medicine")
    assert cleaned == cleaned.lower()
    for gone in ("<unk>", "cough", "breath", "noise"):
        assert gone not in cleaned
    assert "patient" in cleaned and "medicine" in cleaned


def test_normalize_token_strips_punct_keeps_case() -> None:
    assert ek.normalize_token("EBITDA,") == "EBITDA"
    assert ek.normalize_token('"Trip.com"') == "Trip.com"
    assert ek.normalize_token("(margin)") == "margin"


def test_normalize_token_strips_possessive() -> None:
    assert ek.normalize_token("Vodafone's") == "Vodafone"
    assert ek.normalize_token("shareholders'") == "shareholders"


def test_normalize_token_none_for_nonalpha() -> None:
    assert ek.normalize_token("2008") is None
    assert ek.normalize_token("$5.2") is None
    assert ek.normalize_token("--") is None


@needs_wordfreq
def test_oov_words_are_kept() -> None:
    # Regression: the old pipeline required zipf>0 and dropped OOV proper nouns.
    tx = [(f"u{i}", "our partner Zylofen Qwertium reported") for i in range(6)]
    kept = {k["lemma"] for k in ek.build_keyword_list(tx)["keywords"]}
    assert "zylofen" in kept
    assert "qwertium" in kept


@needs_wordfreq
def test_common_words_are_dropped() -> None:
    tx = [(f"u{i}", "the company margin guidance segment was good") for i in range(8)]
    kept = {k["lemma"] for k in ek.build_keyword_list(tx)["keywords"]}
    assert not (kept & {"the", "company", "margin", "guidance", "segment", "was", "good"})


@needs_wordfreq
def test_casing_preserved_in_surface_top() -> None:
    tx = [(f"u{i}", "EBITDA and CapEx improved") for i in range(6)]
    by = {k["lemma"]: k for k in ek.build_keyword_list(tx)["keywords"]}
    assert by["ebitda"]["surface_top"] == "EBITDA"
    assert by["capex"]["surface_top"] == "CapEx"


@needs_wordfreq
def test_one_form_per_word_dominant_casing() -> None:
    tx = [("u1", "Zylofen Zylofen Zylofen"), ("u2", "zylofen zylofen")]
    entries = [k for k in ek.build_keyword_list(tx)["keywords"] if k["lemma"] == "zylofen"]
    assert len(entries) == 1
    assert entries[0]["local_count"] == 5
    assert entries[0]["surface_top"] == "Zylofen"


@needs_wordfreq
def test_annotation_artifacts_filtered() -> None:
    tx = [(f"u{i}", "inaudible crosstalk Zylofen") for i in range(10)]
    kept = {k["lemma"] for k in ek.build_keyword_list(tx)["keywords"]}
    assert "inaudible" not in kept and "crosstalk" not in kept
    assert "zylofen" in kept


@needs_wordfreq
def test_corpus_noise_filtered() -> None:
    # CORPUS_NOISE keys are dropped even when rare + frequent enough to qualify.
    tx = [(f"u{i}", "cetera EBDA Zylofen") for i in range(10)]
    kept = {k["lemma"] for k in ek.build_keyword_list(tx)["keywords"]}
    assert "cetera" not in kept and "ebda" not in kept
    assert "zylofen" in kept


@needs_wordfreq
def test_min_count_enforced() -> None:
    tx = [(f"u{i}", "Zylofen") for i in range(4)]  # 4 < default min_count 5
    assert "zylofen" not in {k["lemma"] for k in ek.build_keyword_list(tx)["keywords"]}


@needs_wordfreq
def test_angle_tags_stripped() -> None:
    tx = [(f"u{i}", "<inaudible> Zylofen <laugh>") for i in range(6)]
    kept = {k["lemma"] for k in ek.build_keyword_list(tx)["keywords"]}
    assert "zylofen" in kept
    assert "laugh" not in kept and "inaudible" not in kept


def test_load_asr_jsonl(tmp_path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_text('{"sample_id":"s1","ref":"hello world"}\n\n{"sample_id":"s2","ref":"foo"}\n')
    assert ek.load_transcripts_asr_jsonl(p) == [("s1", "hello world"), ("s2", "foo")]
