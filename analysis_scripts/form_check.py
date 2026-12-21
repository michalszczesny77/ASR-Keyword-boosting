import json, sys
from pathlib import Path
from src.keyword_biasing.data.extract_keywords import clean_transcript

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
    return set(clean_transcript(t).split())

# over injected oracle keywords whose base form is NOT literally in GT (GT used an inflection)
n_inflected = 0          # base form not in GT
base_in_or = 0           # base form appears in oracle hyp (model emitted base)
base_in_np = 0           # base form appears in no_prompt hyp
examples = []
for i in range(n):
    o = OR[i]
    kws = o.get("prompt_keywords", [])
    if not kws:
        continue
    gt = toks(o["ref"])
    ohyp = toks(OR[i]["hyp"])
    nhyp = toks(NP[i]["hyp"])
    for kw in kws:
        kwl = kw.lower()
        if kwl in gt:
            continue  # base form literally in GT - not the case we study
        n_inflected += 1
        in_o = kwl in ohyp
        in_n = kwl in nhyp
        base_in_or += in_o
        base_in_np += in_n
        if in_o and not in_n and len(examples) < 6:
            examples.append((kw, OR[i]["ref"], NP[i]["hyp"], OR[i]["hyp"]))

print(f"injected oracle keywords where BASE form NOT in GT (GT used an inflection): {n_inflected}")
print(f"  base form appears in oracle hyp   : {base_in_or} ({100*base_in_or/n_inflected:.1f}%)")
print(f"  base form appears in no_prompt hyp: {base_in_np} ({100*base_in_np/n_inflected:.1f}%)")
print(f"  => prompt-induced base-form output: +{100*(base_in_or-base_in_np)/n_inflected:.1f}pp")
print("\n=== examples (base form added by oracle, absent in no_prompt) ===")
for kw, ref, nh, oh in examples:
    print(f"\nKEYWORD injected (base): {kw!r}")
    print(f"  GT       : {ref[:160]}")
    print(f"  no_prompt: {nh[:160]}")
    print(f"  oracle   : {oh[:160]}")
