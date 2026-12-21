#!/usr/bin/env python3
"""Pre-submit sanity validator for ASR keyword-biasing SLURM jobs.

Recommended for every SLURM job with `--time > 02:00:00` or `--gres=gpu`:
run this validator before submitting the job.

Runs a sequence of checks against the prepared config / inputs / outputs of a
planned `python -m src.keyword_biasing.inference.run_asr` invocation. Prints a
structured PASS/FAIL report; exits non-zero on any FAIL when `--strict`.

Checks (each printed as `[PASS|FAIL] <name>: <evidence>`):

  a. input_files          - keywords.json + dataset dir + config yaml exist
  b. output_target        - output JSONL is fresh OR schema is uniformly POST-FIX
  c. prompt_pipeline      - oracle prompts produce non-empty intersection on >0%
                            samples; reports zero/one/2+ histogram
  d. model_loadability    - whisper_backend importable (no actual model load)
  e. config_alignment     - random_K + checkpoint + whisper model_size sane
  f. critical_fixes       - latest hot-fixes propagated into source tree

No new dependencies. Uses stdlib + already-vendored yaml/pyarrow.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VALID_WHISPER_SIZES = {
    "tiny", "tiny.en", "base", "base.en",
    "small", "small.en", "medium", "medium.en",
    "large", "large-v1", "large-v2", "large-v3",
    "distil-large-v3",
}

POST_FIX_REQUIRED_FIELDS = {"hallucination_filtered"}


@dataclass
class CheckResult:
    name: str
    passed: bool
    evidence: str


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"{path} root is not a mapping")
    return data


# ------------------------------ Check (a) -----------------------------------


def check_input_files(
    *, config_path: Path, dataset_dir: Path, keywords_path: Path
) -> list[CheckResult]:
    results: list[CheckResult] = []

    # config
    if not config_path.exists():
        results.append(CheckResult("input_files.config", False, f"missing: {config_path}"))
    else:
        try:
            cfg = _load_yaml(config_path)
        except Exception as exc:
            results.append(
                CheckResult("input_files.config", False, f"yaml parse fail: {exc}")
            )
        else:
            missing = [s for s in ("asr", "prompt", "dataset", "paths") if s not in cfg]
            if "asr" in cfg and "whisper" not in cfg["asr"]:
                missing.append("asr.whisper")
            if missing:
                results.append(
                    CheckResult(
                        "input_files.config",
                        False,
                        f"missing sections: {missing} in {config_path}",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "input_files.config", True, f"loaded {config_path}, sections OK"
                    )
                )

    # keywords
    if not keywords_path.exists():
        results.append(
            CheckResult("input_files.keywords", False, f"missing: {keywords_path}")
        )
    else:
        try:
            payload = json.loads(keywords_path.read_text())
            kws = payload.get("keywords")
            if not isinstance(kws, list) or not kws:
                raise ValueError("keywords list empty or wrong type")
            first = kws[0]
            if not isinstance(first, dict) or "lemma" not in first:
                raise ValueError("keyword[0] missing 'lemma'")
        except Exception as exc:
            results.append(
                CheckResult("input_files.keywords", False, f"bad schema: {exc}")
            )
        else:
            results.append(
                CheckResult(
                    "input_files.keywords",
                    True,
                    f"{len(kws)} keywords, first lemma={first.get('lemma')!r}",
                )
            )

    # dataset
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        results.append(
            CheckResult("input_files.dataset", False, f"missing dir: {dataset_dir}")
        )
    else:
        parquets = list(dataset_dir.rglob("*.parquet"))
        if not parquets:
            results.append(
                CheckResult(
                    "input_files.dataset", False, f"no .parquet under {dataset_dir}"
                )
            )
        else:
            results.append(
                CheckResult(
                    "input_files.dataset",
                    True,
                    f"{len(parquets)} parquet shards under {dataset_dir}",
                )
            )
    return results


# ------------------------------ Check (b) -----------------------------------


def check_output_target(output_target: Path) -> CheckResult:
    if not output_target.exists():
        return CheckResult(
            "output_target",
            True,
            f"output file does not exist yet (will be created): {output_target}",
        )
    if output_target.stat().st_size == 0:
        return CheckResult(
            "output_target", True, f"output file empty (resumable): {output_target}"
        )
    n_total = 0
    n_post = 0
    bad_lines = 0
    with output_target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            if POST_FIX_REQUIRED_FIELDS.issubset(row.keys()):
                n_post += 1
    if n_total == 0:
        return CheckResult(
            "output_target", True, f"output file has no rows yet: {output_target}"
        )
    if n_post == n_total:
        return CheckResult(
            "output_target",
            True,
            f"{n_total} rows, all POST-FIX schema (safe to resume)",
        )
    return CheckResult(
        "output_target",
        False,
        (
            f"POLLUTED data detected ({n_post}/{n_total} POST-FIX, "
            f"{bad_lines} undecodable) - delete and restart: {output_target}"
        ),
    )


# ------------------------------ Check (c) -----------------------------------


def _iter_parquet_samples(dataset_dir: Path, n: int) -> list[dict]:
    """Yield up to `n` normalized samples from dataset for prompt sanity."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise RuntimeError("pyarrow required for prompt_pipeline check")
    from src.keyword_biasing.inference.run_asr import _normalize_row

    out: list[dict] = []
    for path in sorted(dataset_dir.rglob("*.parquet")):
        table = pq.read_table(path)
        cols = {name: table.column(name).to_pylist() for name in table.column_names}
        for i in range(table.num_rows):
            row = {name: cols[name][i] for name in cols}
            try:
                norm = _normalize_row(row, path)
            except Exception:
                continue
            if norm["ref"].strip().lower() == "ignore_time_segment_in_scoring":
                continue
            out.append(norm)
            if len(out) >= n:
                return out
    return out


def check_prompt_pipeline(
    *,
    dataset_dir: Path,
    keywords_path: Path,
    prompt_config: str,
    n_test_samples: int,
) -> CheckResult:
    if prompt_config != "oracle":
        return CheckResult(
            "prompt_pipeline",
            True,
            f"skipped (prompt-config={prompt_config!r}, only 'oracle' is checked)",
        )
    try:
        from src.keyword_biasing.inference import run_asr
    except Exception as exc:
        return CheckResult("prompt_pipeline", False, f"run_asr import fail: {exc}")

    try:
        keywords = run_asr.load_keywords(keywords_path)
        lemma_surface = run_asr.lemma_to_surface(keywords)
    except Exception as exc:
        return CheckResult("prompt_pipeline", False, f"keyword load fail: {exc}")

    try:
        samples = _iter_parquet_samples(dataset_dir, n_test_samples)
    except Exception as exc:
        return CheckResult("prompt_pipeline", False, f"sample load fail: {exc}")
    if not samples:
        return CheckResult(
            "prompt_pipeline", False, f"no samples loaded from {dataset_dir}"
        )

    hist = {"zero": 0, "one": 0, "two_plus": 0}
    for s in samples:
        try:
            oracle = run_asr.select_oracle_keywords(lemma_surface, s["ref"])
        except Exception as exc:
            return CheckResult(
                "prompt_pipeline", False, f"oracle build failed on sample: {exc}"
            )
        n = len(oracle)
        if n == 0:
            hist["zero"] += 1
        elif n == 1:
            hist["one"] += 1
        else:
            hist["two_plus"] += 1

    non_zero = hist["one"] + hist["two_plus"]
    pct = 100.0 * non_zero / len(samples)
    msg = (
        f"{len(samples)} samples checked, "
        f"hist zero/one/2+={hist['zero']}/{hist['one']}/{hist['two_plus']} "
        f"({pct:.0f}% have >=1 oracle kw)"
    )
    if non_zero == 0:
        return CheckResult(
            "prompt_pipeline", False, msg + " - suggests KL or lemma bug"
        )
    return CheckResult("prompt_pipeline", True, msg)


# ------------------------------ Check (d) -----------------------------------


def check_model_loadability() -> CheckResult:
    try:
        import importlib

        importlib.import_module(
            "src.keyword_biasing.inference.asr_backends.whisper_backend"
        )
    except ImportError as exc:
        return CheckResult("model_loadability", False, f"WhisperBackend import: {exc}")
    except Exception as exc:
        return CheckResult(
            "model_loadability", False, f"unexpected import error: {exc}"
        )
    return CheckResult(
        "model_loadability",
        True,
        "WhisperBackend module importable (model not loaded)",
    )


# ------------------------------ Check (e) -----------------------------------


def check_config_alignment(
    *, config_path: Path, prompt_config: str
) -> list[CheckResult]:
    results: list[CheckResult] = []
    try:
        cfg = _load_yaml(config_path)
    except Exception as exc:
        return [CheckResult("config_alignment", False, f"config load fail: {exc}")]

    # random_K vs run_asr default (20)
    cfg_k = cfg.get("random_K", cfg.get("random_k", cfg.get("K")))
    default_k = 20
    if cfg_k is None:
        results.append(
            CheckResult(
                "config_alignment.random_K",
                False,
                f"random_K missing from {config_path}",
            )
        )
    elif int(cfg_k) != default_k:
        results.append(
            CheckResult(
                "config_alignment.random_K",
                True,
                f"random_K={cfg_k} (differs from default {default_k}; intentional?)",
            )
        )
    else:
        results.append(
            CheckResult(
                "config_alignment.random_K",
                True,
                f"random_K={cfg_k} matches default",
            )
        )

    # whisper model_size
    whisper = cfg.get("asr", {}).get("whisper", {})
    model_size = whisper.get("model_size")
    if model_size is None:
        results.append(
            CheckResult(
                "config_alignment.whisper", False, "asr.whisper.model_size missing"
            )
        )
    elif model_size not in VALID_WHISPER_SIZES:
        results.append(
            CheckResult(
                "config_alignment.whisper",
                False,
                f"unknown whisper model_size {model_size!r}; "
                f"expected one of {sorted(VALID_WHISPER_SIZES)}",
            )
        )
    else:
        results.append(
            CheckResult(
                "config_alignment.whisper", True, f"whisper model_size={model_size}"
            )
        )

    # glclap checkpoint (only if using glclap)
    if prompt_config == "glclap":
        ckpt = cfg.get("glclap", {}).get("checkpoint_path")
        if not ckpt:
            results.append(
                CheckResult(
                    "config_alignment.glclap_ckpt",
                    False,
                    "glclap.checkpoint_path missing",
                )
            )
        elif not Path(ckpt).exists():
            results.append(
                CheckResult(
                    "config_alignment.glclap_ckpt",
                    False,
                    f"glclap checkpoint not found: {ckpt}",
                )
            )
        else:
            results.append(
                CheckResult(
                    "config_alignment.glclap_ckpt", True, f"checkpoint exists: {ckpt}"
                )
            )
    return results


# ------------------------------ Check (f) -----------------------------------


def check_critical_fixes() -> list[CheckResult]:
    results: list[CheckResult] = []

    cm_path = REPO_ROOT / "src/keyword_biasing/inference/compute_metrics.py"
    if not cm_path.exists():
        results.append(
            CheckResult("critical_fixes.compute_metrics", False, f"missing {cm_path}")
        )
    else:
        text = cm_path.read_text()
        pat = re.compile(r"_PUNCT_PATTERN\s*=\s*re\.compile\(r?[\"']\[\^\\w\\s'\]")
        if pat.search(text):
            results.append(
                CheckResult(
                    "critical_fixes.compute_metrics",
                    True,
                    "_PUNCT_PATTERN preserves apostrophes",
                )
            )
        else:
            results.append(
                CheckResult(
                    "critical_fixes.compute_metrics",
                    False,
                    "_PUNCT_PATTERN does not preserve apostrophes (regex mismatch)",
                )
            )

    me_path = REPO_ROOT / "src/keyword_biasing/inference/mini_experiment.py"
    if not me_path.exists():
        results.append(
            CheckResult("critical_fixes.mini_experiment", False, f"missing {me_path}")
        )
    else:
        text = me_path.read_text()
        if "schema_arrow.names" in text:
            results.append(
                CheckResult(
                    "critical_fixes.mini_experiment",
                    True,
                    "uses schema_arrow.names for audio-column check",
                )
            )
        else:
            results.append(
                CheckResult(
                    "critical_fixes.mini_experiment",
                    False,
                    "missing schema_arrow.names (uses stale schema.names)",
                )
            )

    wb_path = (
        REPO_ROOT
        / "src/keyword_biasing/inference/asr_backends/whisper_backend.py"
    )
    if wb_path.exists():
        results.append(
            CheckResult("critical_fixes.whisper_backend", True, f"exists: {wb_path}")
        )
    else:
        results.append(
            CheckResult(
                "critical_fixes.whisper_backend",
                False,
                f"missing: {wb_path}",
            )
        )
    return results


# ------------------------------ Orchestration -------------------------------


def run_all_checks(args: argparse.Namespace) -> list[CheckResult]:
    dataset_dir = args.tedlium_dir if args.tedlium_dir else args.earnings22_dir
    if dataset_dir is None:
        return [
            CheckResult(
                "input_files.dataset",
                False,
                "neither --tedlium-dir nor --earnings22-dir provided",
            )
        ]

    results: list[CheckResult] = []
    results += check_input_files(
        config_path=args.config,
        dataset_dir=dataset_dir,
        keywords_path=args.keywords,
    )
    results.append(check_output_target(args.output_target))

    # Skip prompt-pipeline check if inputs failed (avoid cascading errors).
    inputs_ok = all(r.passed for r in results if r.name.startswith("input_files."))
    if inputs_ok:
        results.append(
            check_prompt_pipeline(
                dataset_dir=dataset_dir,
                keywords_path=args.keywords,
                prompt_config=args.prompt_config,
                n_test_samples=args.n_test_samples,
            )
        )
    else:
        results.append(
            CheckResult(
                "prompt_pipeline", False, "skipped because input_files failed"
            )
        )

    results.append(check_model_loadability())
    results += check_config_alignment(
        config_path=args.config, prompt_config=args.prompt_config
    )
    results += check_critical_fixes()
    return results


def emit_report(results: list[CheckResult]) -> tuple[int, int]:
    passed = 0
    failed = 0
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] {r.name}: {r.evidence}")
        if r.passed:
            passed += 1
        else:
            failed += 1
    print(f"OK: {passed} passed / {failed} failed")
    return passed, failed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pre-submit sanity validator for ASR keyword-biasing jobs."
    )
    p.add_argument("--config", required=True, type=Path)
    p.add_argument(
        "--prompt-config", required=True, choices=("no_prompt", "random", "oracle", "glclap")
    )
    p.add_argument("--tedlium-dir", type=Path, default=None)
    p.add_argument("--earnings22-dir", type=Path, default=None)
    p.add_argument("--keywords", required=True, type=Path)
    p.add_argument("--output-target", required=True, type=Path)
    p.add_argument("--n-test-samples", type=int, default=5)
    # default strict=True; pass --no-strict to disable.
    p.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=True,
        help="exit nonzero on any FAIL (default: true)",
    )
    p.add_argument("--no-strict", dest="strict", action="store_false")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_all_checks(args)
    _, failed = emit_report(results)
    if args.strict and failed > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
