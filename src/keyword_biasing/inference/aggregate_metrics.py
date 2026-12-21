"""Aggregate per-sample ASR JSONL outputs into run-level metrics with bootstrap CI.

Consumes JSONL files produced by `run_asr.py` (the run output schema) and
emits a single JSON file with:

  - per (model, config) run metrics: WER, K-WER, U-WER, Recall@KW, Precision@KW
    each with mean + 95% bootstrap CI + n_samples.
  - diagnostics: per-keyword-bucket WER (samples with >=1 oracle keyword vs 0),
    per-duration-bucket WER (<5s, 5-10s, >10s).
  - paired comparisons between configs per model: delta-mean + CI + p-value.

jiwer is a lazy import (lives in requirements_keyword_biasing.txt, not main reqs).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from src.keyword_biasing.inference.bootstrap import (
    bootstrap_ci,
    paired_bootstrap_pvalue,
)
from src.keyword_biasing.inference.compute_metrics import (
    _default_lemmatizer,
    compute_kwer_uwer,
)

_METRIC_KEYS = ("wer", "kwer", "uwer", "recall_kw", "precision_kw")

_COMPARISON_PAIRS = (
    ("random", "no_prompt"),
    ("oracle", "no_prompt"),
    ("glclap", "no_prompt"),
    ("glclap", "random"),
    ("glclap", "oracle"),
)


def load_jsonl(path: str | Path) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _per_sample_metrics(
    samples: list[dict],
    keyword_lemmas: set[str],
    lemmatize_fn: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    if lemmatize_fn is None:
        lemmatize_fn = _default_lemmatizer()
    rows: list[dict[str, Any]] = []
    for s in samples:
        m = compute_kwer_uwer(
            ref=s.get("ref", ""),
            hyp=s.get("hyp", ""),
            keyword_lemmas=keyword_lemmas,
            lemmatize_fn=lemmatize_fn,
        )
        rows.append(
            {
                "sample_id": s.get("sample_id"),
                "duration_s": s.get("duration_s"),
                **m,
            }
        )
    return rows


def _finite_values(values: Iterable[float]) -> list[float]:
    return [
        float(v)
        for v in values
        if v is not None and not math.isinf(float(v)) and not math.isnan(float(v))
    ]


def _summarize_metric(values: list[float], n_iter: int, seed: int) -> dict[str, float | int]:
    clean = _finite_values(values)
    if not clean:
        return {"value": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n_samples": 0}
    mean, lo, hi = bootstrap_ci(clean, n_iter=n_iter, seed=seed)
    return {"value": mean, "ci_lower": lo, "ci_upper": hi, "n_samples": len(clean)}


def _summarize_run(
    samples: list[dict],
    rows: list[dict[str, Any]],
    n_iter: int,
    seed: int,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key in _METRIC_KEYS:
        metrics[key] = _summarize_metric([r[key] for r in rows], n_iter=n_iter, seed=seed)
    return {
        "n_samples_total": len(samples),
        "metrics": metrics,
    }


def aggregate_run_metrics(
    jsonl_path: str | Path,
    keywords_lemmas: set[str],
    lemmatize_fn: Callable[[str], str] | None = None,
    n_iter: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    if lemmatize_fn is None:
        lemmatize_fn = _default_lemmatizer()
    samples = load_jsonl(jsonl_path)
    rows = _per_sample_metrics(samples, keywords_lemmas, lemmatize_fn)
    return _summarize_run(samples, rows, n_iter, seed)


def _duration_bucket(d: float | None) -> str:
    if d is None:
        return "unknown"
    if d < 5.0:
        return "short_lt_5s"
    if d <= 10.0:
        return "medium_5_to_10s"
    return "long_gt_10s"


def _summarize_diagnostics(
    samples: list[dict],
    rows: list[dict[str, Any]],
    n_iter: int,
    seed: int,
) -> dict[str, Any]:
    with_kw: list[float] = []
    without_kw: list[float] = []
    for r in rows:
        bucket = with_kw if r["n_kw_ref"] >= 1 else without_kw
        if not math.isinf(r["wer"]) and not math.isnan(r["wer"]):
            bucket.append(r["wer"])

    duration_buckets: dict[str, list[float]] = {
        "short_lt_5s": [],
        "medium_5_to_10s": [],
        "long_gt_10s": [],
        "unknown": [],
    }
    for s, r in zip(samples, rows, strict=False):
        b = _duration_bucket(s.get("duration_s"))
        if not math.isinf(r["wer"]) and not math.isnan(r["wer"]):
            duration_buckets[b].append(r["wer"])

    keyword_bucket = {
        "with_keyword": _summarize_metric(with_kw, n_iter=n_iter, seed=seed),
        "without_keyword": _summarize_metric(without_kw, n_iter=n_iter, seed=seed),
    }

    duration_bucket = {
        name: _summarize_metric(vals, n_iter=n_iter, seed=seed)
        for name, vals in duration_buckets.items()
    }

    return {
        "keyword_bucket_wer": keyword_bucket,
        "duration_bucket_wer": duration_bucket,
    }


def aggregate_diagnostics(
    jsonl_path: str | Path,
    keywords_lemmas: set[str],
    lemmatize_fn: Callable[[str], str] | None = None,
    n_iter: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    if lemmatize_fn is None:
        lemmatize_fn = _default_lemmatizer()
    samples = load_jsonl(jsonl_path)
    rows = _per_sample_metrics(samples, keywords_lemmas, lemmatize_fn)
    return _summarize_diagnostics(samples, rows, n_iter, seed)


def _index_by_sample_id(rows: list[dict]) -> dict[str, dict]:
    return {r["sample_id"]: r for r in rows if r.get("sample_id") is not None}


def paired_comparison(
    jsonl_a: str | Path,
    jsonl_b: str | Path,
    keywords_lemmas: set[str],
    lemmatize_fn: Callable[[str], str] | None = None,
    metric: str = "wer",
    n_iter: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    if metric not in _METRIC_KEYS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {_METRIC_KEYS}")

    if lemmatize_fn is None:
        lemmatize_fn = _default_lemmatizer()
    rows_a = _per_sample_metrics(load_jsonl(jsonl_a), keywords_lemmas, lemmatize_fn)
    rows_b = _per_sample_metrics(load_jsonl(jsonl_b), keywords_lemmas, lemmatize_fn)
    return _paired_from_rows(rows_a, rows_b, metric, n_iter, seed)


def _load_keyword_lemmas(keywords_json: str | Path) -> set[str]:
    with open(keywords_json, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and "keywords" in data:
        items = data["keywords"]
    else:
        items = data
    out: set[str] = set()
    for entry in items:
        if isinstance(entry, str):
            out.add(entry.lower())
        elif isinstance(entry, dict):
            lemma = entry.get("lemma") or entry.get("surface") or entry.get("surface_top")
            if lemma:
                out.add(str(lemma).lower())
    return out


def _build_lemmatizer(use_spacy: bool):
    """Return a lemmatizer for K-WER bucketing.

    `use_spacy=True` is the recommended default and matches the lemmatization
    done by `extract_keywords`. `use_spacy=False` short-circuits to `str.lower`
    (for ablations or environments without spaCy).
    """
    if not use_spacy:
        return str.lower
    return _default_lemmatizer()


def _paired_from_rows(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str,
    n_iter: int,
    seed: int,
) -> dict[str, Any]:
    idx_a = _index_by_sample_id(rows_a)
    idx_b = _index_by_sample_id(rows_b)
    only_in_a = sorted(set(idx_a).difference(idx_b))
    only_in_b = sorted(set(idx_b).difference(idx_a))
    common = sorted(set(idx_a).intersection(idx_b))
    deltas: list[float] = []
    n_dropped_nonfinite = 0
    for sid in common:
        va = idx_a[sid][metric]
        vb = idx_b[sid][metric]
        if math.isinf(va) or math.isinf(vb) or math.isnan(va) or math.isnan(vb):
            n_dropped_nonfinite += 1
            continue
        deltas.append(float(vb - va))
    if not deltas:
        return {
            "metric": metric,
            "n_paired": 0,
            "n_only_in_a": len(only_in_a),
            "n_only_in_b": len(only_in_b),
            "n_dropped_nonfinite": n_dropped_nonfinite,
            "delta_mean": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "p_value": 1.0,
        }
    delta_mean, lo, hi = bootstrap_ci(deltas, n_iter=n_iter, seed=seed)
    p = paired_bootstrap_pvalue(deltas, n_iter=n_iter, seed=seed + 1)
    return {
        "metric": metric,
        "n_paired": len(deltas),
        "n_only_in_a": len(only_in_a),
        "n_only_in_b": len(only_in_b),
        "n_dropped_nonfinite": n_dropped_nonfinite,
        "delta_mean": delta_mean,
        "ci_lower": lo,
        "ci_upper": hi,
        "p_value": p,
    }


def run_full_aggregation(
    jsonl_paths: dict[tuple[str, str], str | Path],
    keywords_json: str | Path,
    output_json: str | Path,
    n_iter: int = 1000,
    seed: int = 42,
    use_spacy: bool = True,
    bonferroni: bool = True,
) -> dict[str, Any]:
    keyword_lemmas = _load_keyword_lemmas(keywords_json)
    lemmatize_fn = _build_lemmatizer(use_spacy)

    runs: dict[str, dict[str, Any]] = {}
    models = sorted({m for (m, _c) in jsonl_paths})
    configs_per_model: dict[str, set[str]] = {m: set() for m in models}

    rows_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for (model, config), path in jsonl_paths.items():
        samples = load_jsonl(path)
        rows = _per_sample_metrics(samples, keyword_lemmas, lemmatize_fn)
        rows_cache[(model, config)] = rows
        run_metrics = _summarize_run(samples, rows, n_iter, seed)
        diagnostics = _summarize_diagnostics(samples, rows, n_iter, seed)
        runs[f"{model}|{config}"] = {
            "model": model,
            "config": config,
            "jsonl_path": str(path),
            **run_metrics,
            "diagnostics": diagnostics,
        }
        configs_per_model[model].add(config)

    comparisons: list[dict[str, Any]] = []
    for model in models:
        present = configs_per_model[model]
        for a, b in _COMPARISON_PAIRS:
            # Sign convention: in output, config_a=b (baseline), config_b=a (variant).
            # delta_mean = WER[config_b] - WER[config_a] = WER[variant] - WER[baseline].
            # Negative delta = variant improved over baseline. Variable swap below feeds
            # rows so _paired_from_rows internally computes vb - va = variant - baseline.
            if a not in present or b not in present:
                continue
            rows_a = rows_cache[(model, b)]  # baseline rows (e.g. no_prompt)
            rows_b = rows_cache[(model, a)]  # variant rows (e.g. random/oracle/glclap)
            for metric in _METRIC_KEYS:
                cmp = _paired_from_rows(rows_a, rows_b, metric, n_iter, seed)
                comparisons.append(
                    {
                        "model": model,
                        "config_a": b,  # baseline label
                        "config_b": a,  # variant label
                        **cmp,
                    }
                )

    n_tests = len(comparisons)
    if bonferroni and n_tests > 0:
        for cmp in comparisons:
            raw_p = cmp.get("p_value", 1.0)
            cmp["p_value_raw"] = raw_p
            cmp["p_value_bonferroni"] = min(raw_p * n_tests, 1.0)
            cmp["bonferroni_n_tests"] = n_tests

    payload = {
        "config": {
            "keywords_json": str(keywords_json),
            "n_iter": n_iter,
            "seed": seed,
            "use_spacy_lemmatizer": use_spacy,
            "bonferroni": bonferroni,
            "bonferroni_n_tests": n_tests if bonferroni else 0,
        },
        "runs": runs,
        "paired_comparisons": comparisons,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


_FILENAME_PATTERN_DOC = "asr_{model}_{config}.jsonl"

_KNOWN_CONFIGS = ("no_prompt", "random", "oracle", "glclap")


def _discover_jsonl(
    jsonl_dir: Path, known_configs: tuple[str, ...] = _KNOWN_CONFIGS
) -> dict[tuple[str, str], Path]:
    out: dict[tuple[str, str], Path] = {}
    suffixes = sorted(known_configs, key=len, reverse=True)
    for p in sorted(jsonl_dir.glob("asr_*.jsonl")):
        stem = p.stem
        if not stem.startswith("asr_"):
            continue
        rest = stem[len("asr_") :]
        matched: tuple[str, str] | None = None
        for cfg in suffixes:
            tag = f"_{cfg}"
            if rest.endswith(tag) and len(rest) > len(tag):
                matched = (rest[: -len(tag)], cfg)
                break
            if rest == cfg:
                matched = ("", cfg)
                break
        if matched is None:
            parts = rest.rsplit("_", 1)
            if len(parts) != 2:
                continue
            matched = (parts[0], parts[1])
        out[matched] = p
    return out


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate ASR JSONL outputs into run-level metrics + paired tests."
    )
    parser.add_argument(
        "--jsonl-dir",
        type=Path,
        required=True,
        help=f"directory with files named {_FILENAME_PATTERN_DOC}",
    )
    parser.add_argument(
        "--keywords", type=Path, required=True, help="keywords.json from extract_keywords"
    )
    parser.add_argument("--output", type=Path, required=True, help="output JSON path")
    parser.add_argument("--bootstrap-iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-use-spacy",
        dest="use_spacy",
        action="store_false",
        help="skip spaCy lemmatization (fall back to str.lower); default uses en_core_web_md",
    )
    parser.add_argument(
        "--no-bonferroni",
        dest="bonferroni",
        action="store_false",
        help="skip Bonferroni multiple-comparison correction; default applies it",
    )
    parser.set_defaults(use_spacy=True, bonferroni=True)
    args = parser.parse_args()

    jsonl_paths = _discover_jsonl(args.jsonl_dir)
    if not jsonl_paths:
        raise SystemExit(f"no asr_*.jsonl files found under {args.jsonl_dir}")

    run_full_aggregation(
        jsonl_paths=jsonl_paths,
        keywords_json=args.keywords,
        output_json=args.output,
        n_iter=args.bootstrap_iter,
        seed=args.seed,
        use_spacy=args.use_spacy,
        bonferroni=args.bonferroni,
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    cli()
