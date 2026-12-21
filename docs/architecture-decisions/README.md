# Architecture Decision Records

## What is an ADR?

An Architecture Decision Record (ADR) is a short markdown document that captures one significant architectural choice: the context that forced the decision, the alternatives that were considered, the decision itself, and the consequences.

ADRs are append-only. We do not edit a decision after it is recorded; if the situation changes, we write a new ADR that supersedes the old one and link them both ways.

## Format

Each ADR uses these sections:

- **Status** - one of: Proposed, Accepted, Superseded by ADR-NNN, Deprecated.
- **Date** - `YYYY-MM-DD` when the decision was made.
- **Context** - what problem or constraint forced the decision.
- **Decision** - what we decided.
- **Alternatives considered** - what else we looked at, and why we did not pick them.
- **Consequences** - what we accept (good and bad) by taking this decision.

## Naming

`adr-NNN-short-kebab-case-title.md`, three-digit zero-padded number, monotonically increasing.

## Index

| # | Title | Status | Date |
|---|---|---|---|
| 001 | [H100, not A100, for GLCLAP training](adr-001-h100-not-a100.md) | Accepted | 2026-04-25 |
| 002 | [Data2Vec2-large as the audio encoder](adr-002-data2vec2-encoder.md) | Accepted | 2026-04-18 |
| 003 | [Separate frozen and unfrozen training modules](adr-003-frozen-unfrozen-split.md) | Accepted | 2026-05-06 |
| 004 | [Split src/ into glclap and keyword_biasing packages](adr-004-glclap-keyword-biasing-split.md) | Accepted | 2026-05-20 |

## When to write a new ADR

- A non-obvious choice with multiple plausible alternatives.
- A choice that future contributors will want to question ("why did they do it this way?").
- A choice that constrains future work (hardware target, dataset, model family).
- A choice forced by a constraint that may go away later (so the next person knows when to re-evaluate).

When in doubt, write it. The cost of an unnecessary ADR is one short markdown file; the cost of a missing ADR is hours of code archaeology.
