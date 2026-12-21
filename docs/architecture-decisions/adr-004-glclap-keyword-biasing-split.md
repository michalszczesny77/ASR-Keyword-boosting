# ADR-004: Split `src/` into `glclap/` and `keyword_biasing/` packages

## Status

ACCEPTED (2026-05-20)

## Context

Before this decision, `src/` was a flat layout of `models/`, `data/`, `training/`, `inference/`, all written assuming a single goal: train and evaluate a GLCLAP audio-text retriever. We're now adding a new line of work - keyword biasing for off-the-shelf ASR (Whisper, Parakeet) with per-sample keyword prompts - which is a different module with its own data flow, models, and metrics, but shares some utilities (config loader, possibly batch helpers).

Without restructuring, the new module would either (a) sit awkwardly next to GLCLAP code under the same `src/{models,data,...}` flat dirs, mixing two unrelated concerns, or (b) live entirely outside `src/`, breaking the existing import contract for tests and notebooks.

## Decision

Split `src/` into:

- `src/glclap/` - everything that exists today (encoders, projections, GLCLAP model, dataset, dataloader, training loops, inference). Moved verbatim with import updates.
- `src/keyword_biasing/` - empty placeholder skeleton with `models/`, `data/`, `training/`, `inference/` subdirs, ready for Phase 2 implementation.
- `src/common/` - cross-module utilities. Initially just `config.py` (moved from `src/config.py`).

The split is enforced at the package boundary: `src/glclap/` MUST NOT import from `src/keyword_biasing/`, and vice-versa. Shared code goes in `src/common/`.

## Rationale

- **Module identity stays clear.** A reader landing in `src/keyword_biasing/` knows immediately it's not part of GLCLAP.
- **Independent test surface.** Tests can target `tests/glclap/...` and `tests/keyword_biasing/...` later without coupling.
- **Config & SLURM organization mirrors src/.** `configs/<module>/...`, `scripts/slurm/<module>/...`, `eval_results/<module>/...` - consistent rule across the repo.
- **Future modules drop in cleanly.** If we add a third concern (e.g., `src/diarization/`), the precedent is set.
- **Forward dependency is one-way.** `keyword_biasing` may need `glclap` (GLCLAP as retriever in the biasing pipeline); `glclap` never needs `keyword_biasing`. The package layout enforces this direction.

## Alternatives considered

1. **Keep flat `src/{models,data,...}`.** Rejected: keyword biasing models (Whisper / Parakeet adapters, retrieval interface) have nothing to do with the GLCLAP audio encoder. Coexistence would force module files to namespace-prefix internally (`src/models/glclap_encoders.py`, `src/models/keyword_biasing_whisper_wrapper.py`), which is the same split but worse.
2. **Two repos.** Rejected: keyword biasing depends on the GLCLAP retriever as a component. Two repos forces a release/install cycle that's overkill for two pieces under active joint development.
3. **`src/glclap/` only, plus a sibling `experiments/keyword_biasing/` outside src.** Rejected: makes the experiment code feel non-canonical and complicates Python imports (sys.path manipulation, no package layout).

## Consequences

Positive:
- Clear module boundaries enforced by directory structure.
- Configs, SLURM scripts, eval results, ADRs all follow the `<module>/...` pattern - one rule across the repo.
- `src/keyword_biasing/` README documents the planned layout, giving the next contributor a clear starting point.

Negative:
- All existing import paths changed (`src.models.glclap` → `src.glclap.models.glclap`, etc.). Tests, scripts, notebooks, docs all had to be updated in one sweep on 2026-05-20.
- One extra package layer adds visual depth to imports.
- `src/common/` risks becoming a junk drawer if discipline slips; rule: items go there only when 2+ sibling modules depend on them.

## Related

- `src/keyword_biasing/README.md` - module layout and usage.
- `docs/README.md` - documentation index.
