# ADR 003: Separate frozen and unfrozen training modules

- **Status:** Accepted
- **Date:** 2026-05-06

## Context

The project supports two training regimes:

1. **Frozen.** Encoders run in eval mode under `torch.no_grad()`; only the projection heads and the learnable temperature are trained. Small checkpoint (projection heads + temperature, a few MB).
2. **Unfrozen.** Encoders also trainable, with discriminative learning rates (encoder LR much smaller than projection LR), three optimizer parameter groups (encoders, projections, temperature), and full-model checkpoints (~2.5 GB).

Initially the project had a single training codepath with a `freeze: bool` flag. As the unfrozen regime grew (separate optimizer construction, separate checkpoint format, DDP-only path with cross-GPU `all_gather`, gradient-checkpointing-with-DDP gotchas, encoder-train-mode-vs-projection-train-mode subtleties), the single-codepath approach started accumulating mode-specific branches everywhere. Two specific incidents motivated the split:

- A bug where `torch.no_grad()` was applied unconditionally inside the encoder forward. The frozen path worked; the unfrozen path silently never accumulated encoder gradients. Caught during the 2026-05-01 code review only because we explicitly tested both modes.
- During the 2026-05-06 refactor we wanted to add DDP. DDP plus gradient checkpointing requires `use_reentrant=False`, which is unfrozen-only. Adding this conditionally to a shared codepath made it harder to reason about which branches ran in which mode.

## Decision

Split frozen and unfrozen training into distinct modules:

- `src/glclap/training/frozen.py`, `src/glclap/training/main_frozen.py`, `configs/frozen_*.yaml`, `scripts/local/train_frozen.sh`, `scripts/slurm_frozen_*.sh`.
- `src/glclap/training/unfrozen.py`, `src/glclap/training/main_unfrozen.py`, `configs/unfrozen_*.yaml`, `scripts/local/train_unfrozen.sh`, `scripts/slurm_unfrozen_*.sh`.

Shared code stays in `src/models/`, `src/data/`, `src/inference/`, and `src/glclap/training/distributed.py`. The encoder class `AudioEncoder` and `TextEncoder` accept a `freeze: bool` flag that conditions only the forward (eval mode + `torch.no_grad()` vs train mode + `nullcontext()`). The flag does not branch on optimizer construction, checkpoint format, or DDP setup; those are entirely in the per-mode training module.

Frozen checkpoints save projection heads and temperature only. Unfrozen checkpoints save the full model state dict. The two formats are not interchangeable.

## Alternatives considered

1. **Single codepath with `mode: str` flag.** What we had before. Rejected because the diverging requirements (optimizer groups, checkpoint format, DDP, gradient checkpointing) made the shared module hard to reason about and caused at least one silent correctness bug.
2. **Frozen as a special case of unfrozen with encoder LR = 0.** Mathematically equivalent for the gradient computation but wastes memory (full encoder gradients allocated, then zeroed), wastes compute (encoder backward still runs), and produces unnecessarily large checkpoints. Rejected.
3. **Single codepath with extensive use of subclasses / strategy pattern.** Would work but adds indirection for a two-case enum. The two modes are not going to grow to N modes. Rejected as over-engineering.
4. **Drop frozen entirely.** Tempting, but frozen is a useful baseline (it isolates "the projection alone can solve this") and a fast iteration mode on weaker hardware. Kept.

## Consequences

**Accepted:**
- Some code duplication between `train_frozen.py` and `train_unfrozen.py` (training loop boilerplate, logging, eval call). We accept this as cheaper than the cognitive load of shared-with-branches.
- Two sets of configs, scripts, and SLURM jobs to maintain. They are kept symmetric in naming so the parallel is obvious.
- Frozen and unfrozen checkpoints are not interchangeable. Eval and inference loaders inspect the checkpoint to determine the mode.
- Frozen files are treated as a stable reference implementation. We do not refactor them when changing unfrozen code unless the change is a shared-module fix.

**Gained:**
- Each module is independently readable. Adding a feature to unfrozen (DDP, gradient checkpointing, optimizer state in checkpoints) does not require thinking about whether it breaks frozen.
- Backward-compatibility aliases (`FrozenAudioEncoder = AudioEncoder`) keep older configs and external scripts working.
- At the time of the split, 77 tests covered both paths, and a review verified gradient flow, checkpoint round-trip, encoder mode, loss compatibility, config params, stale references, and import chains. Zero critical bugs were found in the split.

**Risks (low):**
- A future shared bugfix may need to be applied in both modules. Mitigation: tests cover both paths, and the modules are kept structurally parallel so a side-by-side diff is easy.
