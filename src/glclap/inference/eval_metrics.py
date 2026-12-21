"""Threshold sweep and AUC-ROC computation for retrieval evaluation.

Inputs are flat per-keyword scores and binary labels (1=positive, 0=negative).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ThresholdSweepResult:
    """Results of sweeping the decision threshold across the score range."""

    rows: list[dict] = field(default_factory=list)
    best_threshold: float = 0.0
    best_f1: float = 0.0
    best_row: str = ""
    auc_roc: float = 0.0
    score_min: float = 0.0
    score_max: float = 0.0


def compute_threshold_sweep(
    scores: list[float],
    labels: list[int],
    *,
    num_steps: int = 20,
    verbose: bool = True,
) -> ThresholdSweepResult:
    """Sweep thresholds linearly across [min, max] and report best F1 + AUC-ROC.

    Each row records (threshold, accuracy, precision, recall, f1). AUC-ROC
    is computed via trapezoidal integration over the sorted score list with
    tie handling.
    """

    result = ThresholdSweepResult()
    if not scores:
        return result

    result.score_min = min(scores)
    result.score_max = max(scores)
    if verbose:
        print(f"Score range: [{result.score_min:.4f}, {result.score_max:.4f}]")
        print(
            f"{'Threshold':>10} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'TP':>6} {'FP':>6} {'TN':>6} {'FN':>6}"
        )

    thresholds = sorted(
        set(
            [
                round(result.score_min + i * (result.score_max - result.score_min) / num_steps, 4)
                for i in range(num_steps + 1)
            ]
            + [round(result.score_min - 0.01, 4), round(result.score_max + 0.01, 4)]
        )
    )

    for t in thresholds:
        tp = sum(1 for s, l in zip(scores, labels, strict=False) if s >= t and l == 1)
        fp = sum(1 for s, l in zip(scores, labels, strict=False) if s >= t and l == 0)
        tn = sum(1 for s, l in zip(scores, labels, strict=False) if s < t and l == 0)
        fn = sum(1 for s, l in zip(scores, labels, strict=False) if s < t and l == 1)
        total = tp + fp + tn + fn
        acc = (tp + tn) / max(1, total)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1_val = 2 * prec * rec / max(1e-8, prec + rec)
        row = f"{t:>10.4f} {acc:>8.4f} {prec:>8.4f} {rec:>8.4f} {f1_val:>8.4f} {tp:>6} {fp:>6} {tn:>6} {fn:>6}"
        if verbose:
            print(row)
        result.rows.append(
            {
                "threshold": round(t, 4),
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1_val, 4),
            }
        )
        if f1_val > result.best_f1:
            result.best_f1 = f1_val
            result.best_threshold = t
            result.best_row = row

    # AUC-ROC (trapezoidal, with tie handling)
    scored = sorted(zip(scores, labels, strict=False), key=lambda x: -x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    tp_count = 0
    fp_count = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auc = 0.0
    i = 0
    while i < len(scored):
        j = i
        while j < len(scored) and scored[j][0] == scored[i][0]:
            if scored[j][1] == 1:
                tp_count += 1
            else:
                fp_count += 1
            j += 1
        tpr = tp_count / max(1, n_pos)
        fpr = fp_count / max(1, n_neg)
        auc += 0.5 * (tpr + prev_tpr) * (fpr - prev_fpr)
        prev_tpr = tpr
        prev_fpr = fpr
        i = j

    result.auc_roc = auc
    return result
