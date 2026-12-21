import json, sys, random
from pathlib import Path
import numpy as np
from src.keyword_biasing.inference.compute_metrics import compute_kwer_uwer, _default_lemmatizer
from src.keyword_biasing.inference.bootstrap import bootstrap_ci, paired_bootstrap_pvalue
from src.keyword_biasing.inference.run_asr import load_keywords

DIR = Path(sys.argv[1]); KLPATH = Path(sys.argv[2])
kl_lemmas = [k["lemma"] for k in load_keywords(KLPATH)]

def load_list(name):
    rows = []
    with open(DIR / f"asr_whisper_{name}_earnings22.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

NP, OR, RD = load_list("no_prompt"), load_list("oracle"), load_list("random")
n = min(len(NP), len(OR), len(RD))
bearing = [i for i in range(n) if OR[i].get("n_prompt_keywords", 0) >= 1]
print(f"keyword-bearing: {len(bearing)}")
lem = _default_lemmatizer()

def metrics(cfg, idset):
    rows = [compute_kwer_uwer(cfg[i]["ref"], cfg[i]["hyp"], kl_lemmas, lemmatize_fn=lem) for i in idset]
    kwer = [r["kwer"] for r in rows]
    uwer = [r["uwer"] for r in rows]
    sc = sum(r["n_kw_correct"] for r in rows)
    sref = sum(r["n_kw_ref"] for r in rows)
    shyp = sum(r["n_kw_hyp"] for r in rows)
    return {
        "kwer": kwer, "uwer": uwer,
        "K-WER": 100*np.mean(kwer), "U-WER": 100*np.mean(uwer),
        "recall_corpus": 100*sc/sref if sref else 0.0,
        "precision_corpus": 100*sc/shyp if shyp else 0.0,
        "n_kw_ref": sref, "n_kw_hyp": shyp, "n_kw_correct": sc,
    }

print("computing (no_prompt)..."); mnp = metrics(NP, bearing)
print("computing (oracle)...");    mor = metrics(OR, bearing)
print("computing (random)...");    mrd = metrics(RD, bearing)

print("\n=== decomposition on keyword-bearing segments ===")
print(f"{'config':10s} {'K-WER':>8s} {'U-WER':>8s} {'Recall@KW':>10s} {'Prec@KW':>9s}  (n_kw_ref={mnp['n_kw_ref']})")
for label, m in [("no_prompt", mnp), ("oracle", mor), ("random", mrd)]:
    print(f"{label:10s} {m['K-WER']:7.2f}% {m['U-WER']:7.2f}% {m['recall_corpus']:9.2f}% {m['precision_corpus']:8.2f}%")

def pair(a, b, key, label):
    da = [x - y for x, y in zip(a[key], b[key])]
    mm, lo, hi = bootstrap_ci(da); p = paired_bootstrap_pvalue(da)
    sig = "SIGNIFICANT" if p < 0.05 else "ns"
    print(f"  {label:22s} d{key.upper()}={100*mm:+.3f}pp CI[{100*lo:+.3f},{100*hi:+.3f}] p={p:.4f} {sig}")

print("\n=== paired deltas (oracle - no_prompt) ===")
pair(mor, mnp, "kwer", "oracle-no_prompt")
pair(mor, mnp, "uwer", "oracle-no_prompt")
print("=== paired deltas (random - no_prompt) ===")
pair(mrd, mnp, "kwer", "random-no_prompt")
pair(mrd, mnp, "uwer", "random-no_prompt")
