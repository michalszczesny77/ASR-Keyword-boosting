"""Tests for the keyword-biasing pre-flight sanity gate."""

from __future__ import annotations

import pytest

from src.keyword_biasing.inference import preflight_gate as pg

KEYWORDS = [
    {"lemma": "ebitda", "surface_top": "ebitda"},
    {"lemma": "capex", "surface_top": "capex"},
    {"lemma": "margin", "surface_top": "margins"},
    {"lemma": "revenue", "surface_top": "revenue"},
    {"lemma": "guidance", "surface_top": "guidance"},
]
LS = {k["lemma"]: k["surface_top"] for k in KEYWORDS}


def _md_available() -> bool:
    try:
        import spacy

        spacy.load("en_core_web_md", disable=["parser", "ner"])
        return True
    except Exception:
        return False


requires_md = pytest.mark.skipif(not _md_available(), reason="en_core_web_md not installed")


def test_keyword_list_ok() -> None:
    assert pg.check_keyword_list(KEYWORDS).passed


def test_keyword_list_empty_blocks() -> None:
    r = pg.check_keyword_list([])
    assert not r.passed and r.blocking_failure


def test_keyword_list_missing_lemma_blocks() -> None:
    assert not pg.check_keyword_list([{"surface_top": "x"}]).passed


def test_no_prompt_is_empty() -> None:
    assert pg.check_no_prompt(LS).passed


def test_random_distinct_and_sized() -> None:
    samples = [{"sample_id": f"s{i}", "ref": "x"} for i in range(10)]
    r = pg.check_random(samples, LS, random_k=3, seed=42)
    assert r.passed


def test_random_caps_at_kl_size() -> None:
    samples = [{"sample_id": f"s{i}", "ref": "x"} for i in range(3)]
    # K larger than KL -> expected = len(KL); still no dupes, still passes
    r = pg.check_random(samples, LS, random_k=99, seed=42)
    assert r.passed


def test_audio_ref_alignment_flags_bad_wps() -> None:
    samples = [{"sample_id": "s0", "ref": "one two three", "duration_s": 0.1}]  # 30 wps
    assert not pg.check_audio_ref_alignment(samples).passed


def test_audio_ref_alignment_ok() -> None:
    samples = [{"sample_id": "s0", "ref": " ".join(["w"] * 30), "duration_s": 15.0}]  # 2 wps
    assert pg.check_audio_ref_alignment(samples).passed


@requires_md
def test_density_pass_when_keywords_present() -> None:
    samples = [
        {"sample_id": "s0", "ref": "our ebitda and revenue grew"},
        {"sample_id": "s1", "ref": "capex guidance was raised"},
    ]
    r = pg.check_density(samples, LS, min_coverage=0.5, min_keyword_bearing=1)
    assert r.passed


@requires_md
def test_density_blocks_when_sparse() -> None:
    samples = [
        {"sample_id": "s0", "ref": "good morning everyone thank you"},
        {"sample_id": "s1", "ref": "we are happy to be here today"},
    ]
    r = pg.check_density(samples, LS, min_coverage=0.25, min_keyword_bearing=1)
    assert not r.passed and r.blocking_failure


@requires_md
def test_oracle_spec_holds() -> None:
    samples = [{"sample_id": "s0", "ref": "our ebitda margins improved this quarter"}]
    spec, _fidelity = pg.check_oracle_invariant(samples, LS)
    assert spec.passed


@requires_md
def test_run_gate_clears_on_good_setup() -> None:
    samples = [
        {
            "sample_id": f"s{i}",
            "ref": "our ebitda revenue and capex guidance improved",
            "duration_s": 6.0,
        }
        for i in range(5)
    ]
    results = pg.run_gate(samples, KEYWORDS, random_k=3, min_coverage=0.5, min_keyword_bearing=1)
    assert not any(r.blocking_failure for r in results)
    assert "GATE:" in pg.format_report(results)
