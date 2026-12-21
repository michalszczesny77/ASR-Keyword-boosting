import json, sys, random
from pathlib import Path
import numpy as np
from src.keyword_biasing.inference.compute_metrics import compute_wer, compute_kwer_uwer, _default_lemmatizer
from src.keyword_biasing.inference.bootstrap import bootstrap_ci, paired_bootstrap_pvalue
from src.keyword_biasing.inference.run_asr import load_keywords

DIR = Path(sys.argv[1])
KLPATH = Path(sys.argv[2])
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
print(f"lines: no_prompt={len(NP)} oracle={len(OR)} random={len(RD)} -> pairing {n} by index")

# verify line-index pairing: refs must match across configs at sampled indices
random.seed(42)
mism = 0
for i in random.sample(range(n), min(2000, n)):
    if not (NP[i]["ref"] == OR[i]["ref"] == RD[i]["ref"]):
        mism += 1
print(f"ref-alignment check: {mism}/2000 mismatched indices "
      f"({'OK - index pairing valid' if mism == 0 else 'BROKEN - order differs!'})")
if mism > 0:
    sys.exit("ABORT: line order differs across configs; index pairing invalid")

idx = list(range(n))
bearing = [i for i in idx if OR[i].get("n_prompt_keywords", 0) >= 1]
print(f"keyword-bearing (oracle>=1 kw): {len(bearing)} ({100*len(bearing)/n:.1f}%)")

def wsafe(r):
    w = compute_wer(r["ref"], r["hyp"])
    return None if w == float("inf") else w

def mean_wer(cfg, idset):
    vals = [w for i in idset if (w := wsafe(cfg[i])) is not None]
    return 100 * float(np.mean(vals)), len(vals)

print("\n=== WER (overall vs keyword-bearing subset) ===")
for label, cfg in [("no_prompt", NP), ("oracle", OR), ("random", RD)]:
    wa, na = mean_wer(cfg, idx)
    wb, nb = mean_wer(cfg, bearing)
    print(f"  {label:9s}: WER_all={wa:.3f}% (n={na})   WER_kwbearing={wb:.3f}% (n={nb})")

def paired(cfgA, cfgB, idset, label):
    deltas, imp, reg, neu = [], 0, 0, 0
    for i in idset:
        wa, wb = wsafe(cfgA[i]), wsafe(cfgB[i])
        if wa is None or wb is None:
            continue
        d = wa - wb
        deltas.append(d)
        imp += d < -1e-9; reg += d > 1e-9; neu += abs(d) <= 1e-9
    m, lo, hi = bootstrap_ci(deltas)
    p = paired_bootstrap_pvalue(deltas)
    sig = "SIGNIFICANT" if p < 0.05 else "ns"
    print(f"  {label:24s}: dWER={100*m:+.3f}pp CI[{100*lo:+.3f},{100*hi:+.3f}] p={p:.4f} {sig}  imp={imp} reg={reg} neu={neu}")

print("\n=== paired WER delta on keyword-bearing (A-B; negative = A better) ===")
paired(OR, NP, bearing, "oracle - no_prompt")
paired(RD, NP, bearing, "random - no_prompt")
paired(OR, RD, bearing, "oracle - random")
print("\n=== paired WER delta on FULL set ===")
paired(OR, NP, idx, "oracle - no_prompt(all)")
paired(RD, NP, idx, "random - no_prompt(all)")

lem = _default_lemmatizer()
def kwer(cfg, idset):
    return [compute_kwer_uwer(cfg[i]["ref"], cfg[i]["hyp"], kl_lemmas, lemmatize_fn=lem)["kwer"] for i in idset]

print("\n=== K-WER on keyword-bearing (error only at keyword positions) ===")
knp, kor, krd = kwer(NP, bearing), kwer(OR, bearing), kwer(RD, bearing)
for label, d in [("no_prompt", knp), ("oracle", kor), ("random", krd)]:
    print(f"  {label:9s}: K-WER={100*float(np.mean(d)):.3f}%")
for la, da, db in [("oracle-no_prompt", kor, knp), ("random-no_prompt", krd, knp)]:
    kd = [a - b for a, b in zip(da, db)]
    m, lo, hi = bootstrap_ci(kd)
    p = paired_bootstrap_pvalue(kd)
    sig = "SIGNIFICANT" if p < 0.05 else "ns"
    print(f"  {la:18s} K-WER: {100*m:+.3f}pp CI[{100*lo:+.3f},{100*hi:+.3f}] p={p:.4f} {sig}")
