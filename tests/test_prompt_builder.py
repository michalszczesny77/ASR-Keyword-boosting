"""Tests for prompt_builder (Whisper initial_prompt)."""

from __future__ import annotations

from src.keyword_biasing.inference import prompt_builder


class _WhitespaceTokenizer:
    def encode(self, text: str) -> list[int]:
        return [hash(tok) & 0xFFFF for tok in text.split()]


def test_module_imports() -> None:
    assert hasattr(prompt_builder, "build_whisper_prompt")


def test_build_whisper_prompt_empty_list_returns_empty_string() -> None:
    assert prompt_builder.build_whisper_prompt([]) == ""


def test_build_whisper_prompt_short_list_returns_joined() -> None:
    assert (
        prompt_builder.build_whisper_prompt(["climate", "carbon", "emissions"])
        == "climate carbon emissions"
    )


def test_build_whisper_prompt_char_estimate_truncates_long_list() -> None:
    keywords = ["abcdefgh"] * 200
    out = prompt_builder.build_whisper_prompt(keywords, max_tokens=10)
    assert len(out) <= 10 * 4
    for word in out.split():
        assert word == "abcdefgh"


def test_build_whisper_prompt_char_estimate_does_not_cut_mid_word() -> None:
    keywords = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    out = prompt_builder.build_whisper_prompt(keywords, max_tokens=3)
    for word in out.split():
        assert word in keywords


def test_build_whisper_prompt_with_tokenizer_respects_budget() -> None:
    tokenizer = _WhitespaceTokenizer()
    keywords = [f"kw{i}" for i in range(50)]
    out = prompt_builder.build_whisper_prompt(keywords, max_tokens=10, tokenizer=tokenizer)
    assert len(out.split()) == 10


def test_build_whisper_prompt_with_tokenizer_drops_trailing_keywords() -> None:
    tokenizer = _WhitespaceTokenizer()
    keywords = ["alpha", "beta", "gamma", "delta"]
    out = prompt_builder.build_whisper_prompt(keywords, max_tokens=2, tokenizer=tokenizer)
    assert out == "alpha beta"


def test_build_whisper_prompt_with_tokenizer_fits_entirely_when_budget_large() -> None:
    tokenizer = _WhitespaceTokenizer()
    keywords = ["a", "b", "c"]
    out = prompt_builder.build_whisper_prompt(keywords, max_tokens=999, tokenizer=tokenizer)
    assert out == "a b c"
