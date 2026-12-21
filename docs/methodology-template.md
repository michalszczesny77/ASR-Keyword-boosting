# Methodology Template

Copy this file when scoping a new experiment. Suggested destination: `docs/experiments/<experiment_name>.md`.

Goal: lock down the experiment design before any compute is spent. Every section below has a purpose; do not skip them unless you can write down why.

---

## 1. Scope

### Goal

One paragraph. What scientific or engineering question does this experiment answer? Frame it as a question with measurable answers, not a vague aspiration.

### Hypotheses

State the null and alternative hypotheses explicitly. Use H0, H1a, H1b notation. Each hypothesis must be testable with a metric defined in section 4.

- **H0:** (the boring default - nothing changes)
- **H1a:** (the optimistic alternative)
- **H1b:** (any additional alternative, e.g., method A vs method B)

### Success criteria

Define what makes the experiment "complete and successful" independently of which hypothesis wins. Negative results are valid if they are statistically significant and methodologically clean.

Example: "The experiment is successful if it returns a statistically significant answer (positive OR negative) for all three hypotheses, with bootstrap 95% CI for each metric and paired-bootstrap p-value for each pairwise comparison."

### Out of scope (v1)

Explicit list of things NOT in this experiment. Forces brevity and prevents scope creep. Mark them for `v2` if they are obvious followups.

---

## 2. Locked Decisions

Table of choices that are fixed before any code is written. Each row should have a one-line rationale.

| # | Decision | Value | Rationale |
|---|---|---|---|
| 1 | Eval dataset | TBD | Why this one |
| 2 | Models | TBD | Why these |
| 3 | Compute | TBD | GPU type, partition, time budget |
| 4 | Random seed | 42 | Reproducibility |
| ... | ... | ... | ... |

Anything in this table is treated as immutable for v1. If it changes, record the decision change in the experiment document and update this table with the date.

---

## 3. Methodology

### Phases with ETA

Break the work into phases. Each phase has clear outputs, a clear dependency on the previous phase, and a realistic compute estimate.

#### Phase 0: Setup (ETA: ...)

| Task | ETA | Output |
|---|---|---|
| ... | ... | ... |

Decision point at the end of Phase 0: what determines whether we proceed?

#### Phase 1: ... (ETA: ...)

(repeat the table)

#### Phase N: Final analysis (ETA: ...)

(repeat the table)

### Dependencies graph

ASCII or text description of which phases block which. Helps decide what can run in parallel.

```
Phase 0 -> Phase 1 -> Phase 2 -> Phase 3 -> Phase 4
                  \-> Phase 2b (parallel)
```

---

## 4. Metrics

### Core metrics

| Metric | Definition | Computed by |
|---|---|---|
| ... | ... | ... |

### Diagnostic metrics

Per-bucket, per-keyword, per-duration, or other slicings that help diagnose where a top-line number comes from.

### Statistics

Bootstrap CI, paired tests, sample-size considerations. State `n_iter`, `alpha`, and `seed` explicitly.

---

## 5. Risks and Mitigations

| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| ... | ... | ... | ... |

---

## 6. Results

(Filled in after the experiment runs. Do not pre-write.)

### Headline numbers

Table of the top-line metric for each condition, with CI.

### Statistical tests

Pairwise comparisons with p-values.

### Diagnostic findings

Per-bucket breakdowns, surprising slices, anything that informs the next experiment.

### Plots

Link to the notebook (`notebooks/<experiment>_results.ipynb`) that regenerates each plot from the saved JSON.

---

## 7. Lessons Learned

(Filled in after the experiment runs.)

- What surprised you?
- What was harder than expected?
- What was easier than expected?
- What would you change about the methodology for v2?
- What followup experiments does this suggest?

---

## 8. Followups (out of scope, captured for v2)

- ...
- ...
