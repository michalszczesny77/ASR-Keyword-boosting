"""4-way aggregated comparison of ASR keyword-prompting configs on Earnings-22.

Configs (the experiment's headline):
  no_prompt  - floor (no keyword prompt)
  random     - control: any plausible domain keywords (K=20). Proves the oracle
               gain is correctness-driven, not a generic priming/format artifact.
  oracle     - ceiling: exact GT keywords for the segment. Upper bound any
               per-segment retriever could reach.
  glclap     - the real GigaSpeech-L-trained retriever's keywords. How close a
               trained retriever gets to the ceiling.

Loads whichever of {no_prompt, oracle, random, glclap} JSONLs exist under the
results dir, verifies line-index pairing (ref must match across present configs
at sampled indices, like analysis_scripts/metrics_e22.py), restricts to the
keyword-bearing subset (oracle n_prompt_keywords>=1) as the PRIMARY population,
and reports the full set alongside.

For every present config it computes WER (all + kw-bearing), K-WER, U-WER,
Recall@KW, Precision@KW. Paired bootstrap (1000 iter, seed 42) deltas vs
no_prompt for oracle/random/glclap on WER + K-WER + U-WER, plus oracle - glclap
(distance to ceiling). Also glclap RETRIEVAL quality vs oracle: per kw-bearing
segment, oracle prompt keywords = ground truth, glclap prompt keywords =
predictions -> Recall/Precision/F1 (mean over segments).

Runs cleanly NOW on the 3 baselines; auto-includes glclap the moment its JSONL
(asr_whisper_glclap_earnings22.jsonl) appears in the results dir.

Usage:
  PYTHONPATH=. .venv/bin/python analysis_scripts/aggregate_4way.py <results_dir> <kl.json> [--out summary.json]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from src.keyword_biasing.inference.bootstrap import bootstrap_ci, paired_bootstrap_pvalue
from src.keyword_biasing.inference.compute_metrics import (
    _default_lemmatizer,
    compute_kwer_uwer,
    compute_wer,
)
from src.keyword_biasing.inference.run_asr import load_keywords

# Display + iteration order. no_prompt is the reference baseline (must be present).
CONFIG_ORDER = ("no_prompt", "oracle", "random", "glclap")
PRIMED_CONFIGS = ("oracle", "random", "glclap")  # everything compared vs no_prompt
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 42
ALIGN_CHECK_N = 2000
ALIGN_CHECK_SEED = 42

_POSSESSIVE = re.compile(r"(?:'s|’s)$")


def _surface_matcher():
    """Surface key fn for K-WER bucketing: lowercase + strip trailing possessive.

    Mirrors extract_keywords.transcript_keys so K-WER matching lines up with the
    SURFACE-based KL + surface oracle (no lemmatization). Use for the rare-KL
    runs; the spaCy lemmatizer path stays the default for the v1 lemma-KL runs.
    """
    return lambda w: _POSSESSIVE.sub("", w.lower())


def jsonl_path(results_dir: Path, name: str) -> Path:
    return results_dir / f"asr_whisper_{name}_earnings22.jsonl"


def load_list(results_dir: Path, name: str) -> list[dict]:
    rows: list[dict] = []
    with jsonl_path(results_dir, name).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def discover_configs(results_dir: Path) -> dict[str, list[dict]]:
    """Load whichever config JSONLs exist, in canonical order."""
    present: dict[str, list[dict]] = {}
    for name in CONFIG_ORDER:
        if jsonl_path(results_dir, name).exists():
            present[name] = load_list(results_dir, name)
    if "no_prompt" not in present:
        raise SystemExit("ABORT: no_prompt JSONL is required as the baseline reference.")
    return present


def verify_pairing(present: dict[str, list[dict]]) -> int:
    """Line-index pairing guard: refs must match across all present configs.

    sample_id is a per-file segment index (not globally unique), so pairing is by
    line index. We verify that by checking refs align across configs at random
    sampled indices. Aborts on any mismatch (order differs -> pairing invalid).
    """
    lengths = {name: len(rows) for name, rows in present.items()}
    n = min(lengths.values())
    print(f"lines: {' '.join(f'{k}={v}' for k, v in lengths.items())} -> pairing {n} by index")
    if len(set(lengths.values())) > 1:
        print(f"  WARNING: configs differ in length; pairing on the common prefix (n={n}).")

    names = list(present.keys())
    random.seed(ALIGN_CHECK_SEED)
    sample_idx = random.sample(range(n), min(ALIGN_CHECK_N, n))
    mism = 0
    for i in sample_idx:
        refs = {present[name][i]["ref"] for name in names}
        if len(refs) > 1:
            mism += 1
    checked = len(sample_idx)
    status = "OK - index pairing valid" if mism == 0 else "BROKEN - order differs!"
    print(f"ref-alignment check ({names}): {mism}/{checked} mismatched ({status})")
    if mism > 0:
        raise SystemExit("ABORT: line order differs across configs; index pairing invalid.")
    return n


def wsafe(row: dict) -> float | None:
    w = compute_wer(row["ref"], row["hyp"])
    return None if w == float("inf") else w


def mean_wer(rows: list[dict], idset: list[int]) -> tuple[float, int]:
    vals = [w for i in idset if (w := wsafe(rows[i])) is not None]
    if not vals:
        return 0.0, 0
    return 100.0 * float(np.mean(vals)), len(vals)


def decomp_metrics(rows: list[dict], idset: list[int], kl_lemmas, lem) -> dict:
    """K-WER / U-WER (per-segment mean) + corpus Recall@KW / Precision@KW."""
    recs = [compute_kwer_uwer(rows[i]["ref"], rows[i]["hyp"], kl_lemmas, lemmatize_fn=lem) for i in idset]
    kwer = [r["kwer"] for r in recs]
    uwer = [r["uwer"] for r in recs]
    n_correct = sum(r["n_kw_correct"] for r in recs)
    n_ref = sum(r["n_kw_ref"] for r in recs)
    n_hyp = sum(r["n_kw_hyp"] for r in recs)
    return {
        "kwer_per_seg": kwer,
        "uwer_per_seg": uwer,
        "K-WER": 100.0 * float(np.mean(kwer)) if kwer else 0.0,
        "U-WER": 100.0 * float(np.mean(uwer)) if uwer else 0.0,
        "recall_kw": 100.0 * n_correct / n_ref if n_ref else 0.0,
        "precision_kw": 100.0 * n_correct / n_hyp if n_hyp else 0.0,
        "n_kw_ref": n_ref,
        "n_kw_hyp": n_hyp,
        "n_kw_correct": n_correct,
    }


def paired_delta(rows_a: list[dict], rows_b: list[dict], idset: list[int]) -> dict:
    """Paired WER delta A - B over idset (negative = A better)."""
    deltas, imp, reg, neu = [], 0, 0, 0
    for i in idset:
        wa, wb = wsafe(rows_a[i]), wsafe(rows_b[i])
        if wa is None or wb is None:
            continue
        d = wa - wb
        deltas.append(d)
        imp += d < -1e-9
        reg += d > 1e-9
        neu += abs(d) <= 1e-9
    return _summarize_delta(deltas, extra={"improved": imp, "regressed": reg, "neutral": neu})


def paired_delta_from_vals(vals_a: list[float], vals_b: list[float]) -> dict:
    """Paired delta from two parallel per-segment value lists (K-WER / U-WER)."""
    deltas = [a - b for a, b in zip(vals_a, vals_b, strict=True)]
    return _summarize_delta(deltas)


def _summarize_delta(deltas: list[float], extra: dict | None = None) -> dict:
    m, lo, hi = bootstrap_ci(deltas, n_iter=BOOTSTRAP_ITERS, seed=BOOTSTRAP_SEED)
    p = paired_bootstrap_pvalue(deltas, n_iter=BOOTSTRAP_ITERS, seed=BOOTSTRAP_SEED)
    out = {
        "n": len(deltas),
        "mean_pp": 100.0 * m,
        "ci_lo_pp": 100.0 * lo,
        "ci_hi_pp": 100.0 * hi,
        "p": p,
        "significant": bool(p < 0.05),
    }
    if extra:
        out.update(extra)
    return out


def glclap_retrieval_quality(oracle: list[dict], glclap: list[dict], bearing: list[int]) -> dict:
    """Treat oracle prompt keywords as GT, glclap prompt keywords as predictions.

    Per kw-bearing segment compute Recall / Precision / F1 on the surface-form sets,
    then average over segments. Empty-prediction segments contribute precision=0
    (a retriever that predicts nothing for a kw-bearing segment scores 0 precision
    and 0 recall there); recall=0 likewise when nothing relevant is retrieved.
    """
    recalls, precisions, f1s = [], [], []
    for i in bearing:
        gt = set(oracle[i].get("prompt_keywords", []))
        pred = set(glclap[i].get("prompt_keywords", []))
        if not gt:
            continue
        tp = len(gt & pred)
        recall = tp / len(gt)
        precision = tp / len(pred) if pred else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(f1)
    n = len(recalls)
    return {
        "n_segments": n,
        "recall": 100.0 * float(np.mean(recalls)) if n else 0.0,
        "precision": 100.0 * float(np.mean(precisions)) if n else 0.0,
        "f1": 100.0 * float(np.mean(f1s)) if n else 0.0,
        "mean_pred_kw": float(np.mean([len(glclap[i].get("prompt_keywords", [])) for i in bearing])) if bearing else 0.0,
        "mean_gt_kw": float(np.mean([len(oracle[i].get("prompt_keywords", [])) for i in bearing])) if bearing else 0.0,
    }


def fmt_delta(d: dict) -> str:
    sig = "SIGNIFICANT" if d["significant"] else "ns"
    return f"{d['mean_pp']:+.3f}pp CI[{d['ci_lo_pp']:+.3f},{d['ci_hi_pp']:+.3f}] p={d['p']:.4f} {sig}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", type=Path, help="dir with asr_whisper_<config>_earnings22.jsonl files")
    ap.add_argument("kl", type=Path, help="keyword list JSON (keywords_earnings22.json)")
    ap.add_argument("--out", type=Path, default=None, help="JSON summary output path (default: <results_dir>/aggregate_4way_summary.json)")
    ap.add_argument("--surface-match", action="store_true", help="surface K-WER matching (lowercase + possessive strip) instead of spaCy lemmas; use for the surface-based rare KL")
    args = ap.parse_args()

    out_path = args.out or (args.results_dir / "aggregate_4way_summary.json")
    kl_entries = load_keywords(args.kl)
    kl_lemmas = [k["lemma"] for k in kl_entries]
    oov_lemmas = [k["lemma"] for k in kl_entries if float(k.get("zipf", 1.0)) == 0.0]
    print(f"KL lemmas: {len(kl_lemmas)}  (OOV zipf==0: {len(oov_lemmas)})")

    present = discover_configs(args.results_dir)
    missing = [c for c in CONFIG_ORDER if c not in present]
    print(f"configs present: {list(present.keys())}" + (f"   (missing: {missing})" if missing else ""))

    n = verify_pairing(present)
    idx = list(range(n))

    # Keyword-bearing subset = oracle has >=1 prompt keyword (primary population).
    # Fall back to random's keyword count only if oracle is absent (won't happen in
    # the headline run, but keeps the script usable on partial sets).
    if "oracle" in present:
        bearing_src, bearing_name = present["oracle"], "oracle"
    elif "random" in present:
        bearing_src, bearing_name = present["random"], "random(fallback)"
    else:
        bearing_src, bearing_name = present["no_prompt"], "none"
    bearing = [i for i in idx if bearing_src[i].get("n_prompt_keywords", 0) >= 1]
    print(f"keyword-bearing subset ({bearing_name} n_prompt_keywords>=1): {len(bearing)} ({100*len(bearing)/n:.1f}%)")

    lem = _surface_matcher() if args.surface_match else _default_lemmatizer()
    print(f"K-WER matcher: {'surface (lowercase+possessive-strip)' if args.surface_match else 'spaCy lemmas'}")

    # --- Per-config metrics ---
    per_config: dict[str, dict] = {}
    print("\n=== Per-config metrics ===")
    print(f"{'config':10s} {'WER_all':>9s} {'WER_kwb':>9s} {'K-WER':>8s} {'U-WER':>8s} {'Recall@KW':>10s} {'Prec@KW':>9s}")
    for name in CONFIG_ORDER:
        if name not in present:
            continue
        rows = present[name]
        wer_all, n_all = mean_wer(rows, idx)
        wer_kwb, n_kwb = mean_wer(rows, bearing)
        dm = decomp_metrics(rows, bearing, kl_lemmas, lem)
        dm_oov = decomp_metrics(rows, bearing, oov_lemmas, lem) if oov_lemmas else None
        per_config[name] = {
            "wer_all": wer_all,
            "wer_kwbearing": wer_kwb,
            "n_all": n_all,
            "n_kwbearing": n_kwb,
            "K-WER": dm["K-WER"],
            "U-WER": dm["U-WER"],
            "recall_kw": dm["recall_kw"],
            "precision_kw": dm["precision_kw"],
            "n_kw_ref": dm["n_kw_ref"],
            "n_kw_hyp": dm["n_kw_hyp"],
            "n_kw_correct": dm["n_kw_correct"],
            "K-WER_oov": dm_oov["K-WER"] if dm_oov else None,
            "recall_kw_oov": dm_oov["recall_kw"] if dm_oov else None,
            "n_kw_ref_oov": dm_oov["n_kw_ref"] if dm_oov else None,
            "n_kw_correct_oov": dm_oov["n_kw_correct"] if dm_oov else None,
            "_kwer_per_seg": dm["kwer_per_seg"],
            "_uwer_per_seg": dm["uwer_per_seg"],
        }
        oov_str = f" | OOV K-WER {dm_oov['K-WER']:6.2f}% R {dm_oov['recall_kw']:6.2f}% (n={dm_oov['n_kw_ref']})" if dm_oov else ""
        print(f"{name:10s} {wer_all:8.3f}% {wer_kwb:8.3f}% {dm['K-WER']:7.3f}% {dm['U-WER']:7.3f}% {dm['recall_kw']:9.3f}% {dm['precision_kw']:8.3f}%{oov_str}")

    # --- Paired bootstrap deltas vs no_prompt (kw-bearing primary, full-set alongside) ---
    np_rows = present["no_prompt"]
    deltas: dict[str, dict] = {}

    print("\n=== Paired deltas vs no_prompt (keyword-bearing; A - no_prompt, negative = A better) ===")
    for name in PRIMED_CONFIGS:
        if name not in present:
            print(f"  {name + ' - no_prompt':28s}: PENDING (config not present)")
            continue
        rows = present[name]
        d_wer_kwb = paired_delta(rows, np_rows, bearing)
        d_wer_all = paired_delta(rows, np_rows, idx)
        d_kwer = paired_delta_from_vals(per_config[name]["_kwer_per_seg"], per_config["no_prompt"]["_kwer_per_seg"])
        d_uwer = paired_delta_from_vals(per_config[name]["_uwer_per_seg"], per_config["no_prompt"]["_uwer_per_seg"])
        deltas[f"{name}-no_prompt"] = {
            "wer_kwbearing": d_wer_kwb,
            "wer_all": d_wer_all,
            "kwer_kwbearing": d_kwer,
            "uwer_kwbearing": d_uwer,
        }
        print(f"  {name + ' - no_prompt':28s} WER : {fmt_delta(d_wer_kwb)}  imp={d_wer_kwb['improved']} reg={d_wer_kwb['regressed']} neu={d_wer_kwb['neutral']}")
        print(f"  {'':28s} KWER: {fmt_delta(d_kwer)}")
        print(f"  {'':28s} UWER: {fmt_delta(d_uwer)}")

    print("\n=== Paired WER deltas vs no_prompt (FULL set) ===")
    for name in PRIMED_CONFIGS:
        if name not in present:
            print(f"  {name + ' - no_prompt(all)':28s}: PENDING")
            continue
        print(f"  {name + ' - no_prompt(all)':28s}: {fmt_delta(deltas[f'{name}-no_prompt']['wer_all'])}")

    # --- oracle - glclap: distance to the ceiling ---
    ceiling_gap = None
    print("\n=== Distance to ceiling (oracle - glclap) ===")
    if "oracle" in present and "glclap" in present:
        d_wer_kwb = paired_delta(present["oracle"], present["glclap"], bearing)
        d_kwer = paired_delta_from_vals(per_config["oracle"]["_kwer_per_seg"], per_config["glclap"]["_kwer_per_seg"])
        d_uwer = paired_delta_from_vals(per_config["oracle"]["_uwer_per_seg"], per_config["glclap"]["_uwer_per_seg"])
        ceiling_gap = {"wer_kwbearing": d_wer_kwb, "kwer_kwbearing": d_kwer, "uwer_kwbearing": d_uwer}
        print(f"  {'oracle - glclap':28s} WER : {fmt_delta(d_wer_kwb)}")
        print(f"  {'':28s} KWER: {fmt_delta(d_kwer)}")
        print(f"  {'':28s} UWER: {fmt_delta(d_uwer)}")
        # Fraction of the oracle gain glclap recovers, on kw-bearing WER.
        if "glclap-no_prompt" in deltas and "oracle-no_prompt" in deltas:
            oracle_gain = deltas["oracle-no_prompt"]["wer_kwbearing"]["mean_pp"]
            glclap_gain = deltas["glclap-no_prompt"]["wer_kwbearing"]["mean_pp"]
            frac = (glclap_gain / oracle_gain) if abs(oracle_gain) > 1e-9 else float("nan")
            ceiling_gap["glclap_fraction_of_oracle_gain"] = frac
            print(f"  glclap recovers {100*frac:.1f}% of the oracle WER gain (kw-bearing).")
    else:
        print("  PENDING: requires both oracle and glclap JSONLs.")

    # --- glclap retrieval quality vs oracle (R/P/F1 over kw-bearing segments) ---
    retrieval = None
    print("\n=== glclap retrieval quality vs oracle (oracle kw = GT, glclap kw = pred; kw-bearing) ===")
    if "oracle" in present and "glclap" in present:
        retrieval = glclap_retrieval_quality(present["oracle"], present["glclap"], bearing)
        print(f"  Recall={retrieval['recall']:.2f}%  Precision={retrieval['precision']:.2f}%  F1={retrieval['f1']:.2f}%  "
              f"(n_seg={retrieval['n_segments']}, mean_pred={retrieval['mean_pred_kw']:.2f}, mean_gt={retrieval['mean_gt_kw']:.2f})")
    else:
        print("  PENDING: requires both oracle and glclap JSONLs.")

    # --- JSON summary dump (strip per-segment arrays) ---
    summary_per_config = {
        name: {k: v for k, v in m.items() if not k.startswith("_")}
        for name, m in per_config.items()
    }
    summary = {
        "results_dir": str(args.results_dir),
        "kl_path": str(args.kl),
        "kl_size": len(kl_lemmas),
        "n_total": n,
        "n_kwbearing": len(bearing),
        "kwbearing_pct": 100.0 * len(bearing) / n if n else 0.0,
        "bearing_source": bearing_name,
        "configs_present": list(present.keys()),
        "configs_missing": missing,
        "bootstrap": {"iters": BOOTSTRAP_ITERS, "seed": BOOTSTRAP_SEED},
        "per_config": summary_per_config,
        "deltas_vs_no_prompt": deltas,
        "oracle_minus_glclap": ceiling_gap,
        "glclap_retrieval_vs_oracle": retrieval,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote JSON summary -> {out_path}")
    if missing:
        print(f"NOTE: {missing} absent. Re-run this script once their JSONL(s) land to fill those rows/deltas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
