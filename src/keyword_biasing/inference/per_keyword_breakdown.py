"""Per-keyword diagnostic breakdown across ASR runs.

For each keyword in the KL and each (model, config) ASR run, computes:

  - n_occurrences: how many times the keyword's lemma appears in GT.
  - n_correct: how many of those positions are correctly transcribed (the lemma
    appears at least as many times in `hyp` as it does in `ref` for that sample;
    multiset min-overlap, same definition used by `compute_metrics.recall_kw`).
  - accuracy = n_correct / n_occurrences.

Then per keyword + model, computes gain vs the `no_prompt` baseline for the
other configs (random / oracle / glclap). Sorts to surface top-20 gainers
(largest accuracy increase under biasing) and bottom-20 losers (regressions).

Output is a long-form DataFrame plus optional wide pivot per model.

pandas is loaded lazily so the rest of the module stays importable without it.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.keyword_biasing.inference.aggregate_metrics import (
    _KNOWN_CONFIGS,
    _build_lemmatizer,
    _discover_jsonl,
    _load_keyword_lemmas,
    load_jsonl,
)


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas not installed - pip install pandas") from exc
    return pd


def _multiset(words: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for w in words:
        out[w] = out.get(w, 0) + 1
    return out


def _per_keyword_counts(
    samples: list[dict],
    keyword_lemmas: set[str],
    lemmatize_fn: Callable[[str], str],
) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for s in samples:
        ref_lemmas = [lemmatize_fn(w) for w in s.get("ref", "").lower().split()]
        hyp_lemmas = [lemmatize_fn(w) for w in s.get("hyp", "").lower().split()]
        ref_ms = _multiset(ref_lemmas)
        hyp_ms = _multiset(hyp_lemmas)
        for lemma, n_ref in ref_ms.items():
            if lemma not in keyword_lemmas:
                continue
            slot = counts.setdefault(lemma, {"n_occurrences": 0, "n_correct": 0})
            slot["n_occurrences"] += n_ref
            slot["n_correct"] += min(n_ref, hyp_ms.get(lemma, 0))
    return counts


def per_keyword_table(
    jsonl_paths: dict[tuple[str, str], str | Path],
    keywords: list[dict] | set[str] | list[str],
    lemmatize_fn: Callable[[str], str] = str.lower,
):
    pd = _require_pandas()

    if isinstance(keywords, set):
        keyword_lemmas = {k.lower() for k in keywords}
    elif keywords and isinstance(keywords[0], dict):
        keyword_lemmas = {
            (k.get("lemma") or k.get("surface") or k.get("surface_top") or "").lower()
            for k in keywords
            if k.get("lemma") or k.get("surface") or k.get("surface_top")
        }
    else:
        keyword_lemmas = {str(k).lower() for k in keywords}
    keyword_lemmas.discard("")

    long_rows: list[dict[str, Any]] = []
    for (model, config), path in jsonl_paths.items():
        samples = load_jsonl(path)
        counts = _per_keyword_counts(samples, keyword_lemmas, lemmatize_fn)
        for lemma in keyword_lemmas:
            slot = counts.get(lemma, {"n_occurrences": 0, "n_correct": 0})
            n_occ = slot["n_occurrences"]
            n_cor = slot["n_correct"]
            acc = (n_cor / n_occ) if n_occ > 0 else float("nan")
            long_rows.append(
                {
                    "lemma": lemma,
                    "model": model,
                    "config": config,
                    "n_occurrences": n_occ,
                    "n_correct": n_cor,
                    "accuracy": acc,
                }
            )

    return pd.DataFrame(long_rows)


def wide_pivot_with_gains(df_long, baseline_config: str = "no_prompt"):
    pd = _require_pandas()
    if df_long.empty:
        return df_long

    occ_per_model = (
        df_long.groupby(["lemma", "model"])["n_occurrences"]
        .max()
        .reset_index()
        .rename(columns={"n_occurrences": "n_occurrences"})
    )

    acc_wide = df_long.pivot_table(
        index=["lemma", "model"],
        columns="config",
        values="accuracy",
        aggfunc="first",
    ).reset_index()
    acc_wide.columns.name = None
    acc_wide = acc_wide.rename(
        columns={c: f"accuracy_{c}" for c in acc_wide.columns if c not in {"lemma", "model"}}
    )

    wide = pd.merge(occ_per_model, acc_wide, on=["lemma", "model"], how="left")

    base_col = f"accuracy_{baseline_config}"
    if base_col in wide.columns:
        for cfg in _KNOWN_CONFIGS:
            if cfg == baseline_config:
                continue
            col = f"accuracy_{cfg}"
            if col in wide.columns:
                wide[f"gain_{cfg}"] = wide[col] - wide[base_col]
    return wide


def top_gainers_and_losers(
    df_wide,
    model: str,
    gain_col: str = "gain_glclap",
    min_occurrences: int = 3,
    n: int = 20,
):
    pd = _require_pandas()
    if gain_col not in df_wide.columns:
        return pd.DataFrame(), pd.DataFrame()
    sub = df_wide[(df_wide["model"] == model) & (df_wide["n_occurrences"] >= min_occurrences)]
    sub = sub.dropna(subset=[gain_col])
    if sub.empty:
        return sub, sub
    gainers = sub.sort_values(gain_col, ascending=False).head(n).reset_index(drop=True)
    losers = sub.sort_values(gain_col, ascending=True).head(n).reset_index(drop=True)
    return gainers, losers


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Per-keyword breakdown of ASR accuracy across runs."
    )
    parser.add_argument("--jsonl-dir", type=Path, required=True)
    parser.add_argument("--keywords", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="output CSV (wide pivot with gains)"
    )
    parser.add_argument("--output-long", type=Path, default=None, help="optional long-form CSV")
    parser.add_argument("--baseline-config", default="no_prompt")
    parser.add_argument("--use-spacy", action="store_true")
    args = parser.parse_args()

    keyword_lemmas = _load_keyword_lemmas(args.keywords)
    lemmatize_fn = _build_lemmatizer(args.use_spacy)
    jsonl_paths = _discover_jsonl(args.jsonl_dir)
    if not jsonl_paths:
        raise SystemExit(f"no asr_*.jsonl files in {args.jsonl_dir}")

    long_df = per_keyword_table(jsonl_paths, list(keyword_lemmas), lemmatize_fn)
    wide_df = wide_pivot_with_gains(long_df, baseline_config=args.baseline_config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    wide_df.to_csv(args.output, index=False)
    if args.output_long is not None:
        args.output_long.parent.mkdir(parents=True, exist_ok=True)
        long_df.to_csv(args.output_long, index=False)
    print(f"wrote {args.output} ({len(wide_df)} rows)")


if __name__ == "__main__":
    cli()
