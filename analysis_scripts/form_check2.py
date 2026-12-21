import json, sys
from pathlib import Path
from src.keyword_biasing.inference.compute_metrics import _clean_text  # lowercases + strips punct + markers

DIR = Path(sys.argv[1])
def load_list(name):
    rows = []
    with open(DIR / f"asr_whisper_{name}_earnings22.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

NP, OR = load_list("no_prompt"), load_list("oracle")
n = min(len(NP), len(OR))

def toks(t):
    return set(_clean_text(t).split())

n_inflected = base_in_or = base_in_np = 0
examples = []
for i in range(n):
    o = OR[i]
    kws = o.get("prompt_keywords", [])
    if not kws:
        continue
    gt = toks(o["ref"]); ohyp = toks(OR[i]["hyp"]); nhyp = toks(NP[i]["hyp"])
    for kw in kws:
        kwl = _clean_text(kw).strip()
        if not kwl or kwl in gt:
            continue  # base form literally in GT (after normalization) -> not an inflection case
        n_inflected += 1
        in_o = kwl in ohyp; in_n = kwl in nhyp
        base_in_or += in_o; base_in_np += in_n
        if in_o and not in_n and len(examples) < 6:
            examples.append((kw, o["ref"], NP[i]["hyp"], OR[i]["hyp"]))

print(f"injected keywords where BASE NOT in GT after normalization (true inflection diff): {n_inflected}")
print(f"  base in oracle hyp   : {base_in_or} ({100*base_in_or/max(1,n_inflected):.1f}%)")
print(f"  base in no_prompt hyp: {base_in_np} ({100*base_in_np/max(1,n_inflected):.1f}%)")
print(f"  prompt-induced base-form output: {100*(base_in_or-base_in_np)/max(1,n_inflected):+.1f}pp")
print("\n=== examples (base in oracle hyp, not in no_prompt) ===")
for kw, ref, nh, oh in examples:
    print(f"\nKEYWORD (base): {kw!r}")
    print(f"  GT       : {_clean_text(ref)[:150]}")
    print(f"  no_prompt: {_clean_text(nh)[:150]}")
    print(f"  oracle   : {_clean_text(oh)[:150]}")
