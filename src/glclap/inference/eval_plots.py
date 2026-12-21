"""Visualization functions for keyword retrieval evaluation results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap


def render_summary_table(data: dict) -> None:
    tc = data.get("training_config", {})
    ec = data.get("eval_config", {})
    m = data.get("metrics", {})

    lines = [
        f"## {data.get('model_tag', 'unknown')} - Evaluation Summary\n",
        f"**Timestamp:** {data.get('timestamp', '?')}\n",
        "### Training Configuration\n",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Epochs trained | {tc.get('epochs_trained', '?')} |",
        f"| Best val loss | {tc.get('best_val_loss', '?')} |",
        f"| Batch size | {tc.get('batch_size', '?')} |",
        f"| Effective batch size | {tc.get('effective_batch_size', '?')} |",
        f"| Learning rate | {tc.get('learning_rate', '?')} |",
        f"| Weight decay | {tc.get('weight_decay', '?')} |",
        f"| Warmup steps | {tc.get('warmup_steps', '?')} |",
        f"| Scheduler | {tc.get('scheduler', '?')} |",
        f"| Freeze audio | {tc.get('freeze_audio', '?')} |",
        f"| Freeze text | {tc.get('freeze_text', '?')} |",
        f"| Projection dim | {tc.get('projection_dim', '?')} |",
        f"| Temperature | {tc.get('temperature', '?')} |",
        "",
        "### Eval Configuration\n",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Split | {ec.get('split', '?')} |",
        f"| Samples evaluated | {ec.get('num_samples_evaluated', '?')} |",
        f"| Samples eligible | {ec.get('num_samples_eligible', '?')} |",
        f"| Num positive | {ec.get('num_positive', '?')} |",
        f"| Num negative | {ec.get('num_negative', '?')} |",
        f"| Negative source | {ec.get('negative_source', 'other-speaker')} |",
        f"| Min audio seconds | {ec.get('min_audio_seconds', '?')} |",
        f"| Seed | {ec.get('seed', '?')} |",
        "",
        "### Metrics\n",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Accuracy | {m.get('accuracy', '?')} |",
        f"| Precision | {m.get('precision', '?')} |",
        f"| Recall | {m.get('recall', '?')} |",
        f"| F1 | {m.get('f1', '?')} |",
        f"| AUC-ROC | {m.get('auc_roc', '?')} |",
        f"| Best threshold | {m.get('best_threshold', '?')} |",
        f"| Best F1 | {m.get('best_f1', '?')} |",
        f"| Avg positive score | {m.get('avg_positive_score', '?')} |",
        f"| Avg negative score | {m.get('avg_negative_score', '?')} |",
        f"| Score gap | {m.get('score_gap', '?')} |",
        f"| Avg latency | {m.get('avg_latency_ms', '?')} ms |",
    ]
    display(Markdown("\n".join(lines)))


def plot_score_distributions(data: dict) -> None:
    pos = data.get("per_sample_scores", {}).get("positive_scores", [])
    neg = data.get("per_sample_scores", {}).get("negative_scores", [])
    if not pos and not neg:
        print("No scores to plot.")
        return

    _fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(
        min(min(pos, default=0), min(neg, default=0)) - 0.02,
        max(max(pos, default=0), max(neg, default=0)) + 0.02,
        50,
    )
    ax.hist(
        pos,
        bins=bins,
        alpha=0.6,
        label=f"Positive (n={len(pos)})",
        color="#2ecc71",
        edgecolor="white",
    )
    ax.hist(
        neg,
        bins=bins,
        alpha=0.6,
        label=f"Negative (n={len(neg)})",
        color="#e74c3c",
        edgecolor="white",
    )

    best_t = data.get("metrics", {}).get("best_threshold")
    if best_t is not None:
        ax.axvline(
            best_t,
            color="#333",
            linestyle="--",
            linewidth=1.5,
            label=f"Best threshold ({best_t:.3f})",
        )

    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution: Positive vs Negative Keywords")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_roc_curve(data: dict) -> None:
    pos = data.get("per_sample_scores", {}).get("positive_scores", [])
    neg = data.get("per_sample_scores", {}).get("negative_scores", [])
    if not pos or not neg:
        print("No scores to plot ROC.")
        return

    all_scores = pos + neg
    all_labels = [1] * len(pos) + [0] * len(neg)
    scored = sorted(zip(all_scores, all_labels, strict=False), key=lambda x: -x[0])

    n_pos = sum(all_labels)
    n_neg = len(all_labels) - n_pos
    tpr_list = [0.0]
    fpr_list = [0.0]
    tp_count = 0
    fp_count = 0
    i = 0
    while i < len(scored):
        j = i
        while j < len(scored) and scored[j][0] == scored[i][0]:
            if scored[j][1] == 1:
                tp_count += 1
            else:
                fp_count += 1
            j += 1
        tpr_list.append(tp_count / max(1, n_pos))
        fpr_list.append(fp_count / max(1, n_neg))
        i = j

    auc_val = data.get("metrics", {}).get("auc_roc", 0)

    _fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(fpr_list, tpr_list, color="#3498db", linewidth=2, label=f"ROC (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="#bbb", linestyle="--", linewidth=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def plot_threshold_sweep(data: dict) -> None:
    sweep = data.get("threshold_sweep", [])
    if not sweep:
        print("No threshold sweep data.")
        return

    thresholds = [d["threshold"] for d in sweep]
    f1s = [d["f1"] for d in sweep]
    precs = [d["precision"] for d in sweep]
    recs = [d["recall"] for d in sweep]

    _fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, f1s, label="F1", linewidth=2, color="#9b59b6")
    ax.plot(thresholds, precs, label="Precision", linewidth=1.5, color="#3498db", linestyle="--")
    ax.plot(thresholds, recs, label="Recall", linewidth=1.5, color="#e67e22", linestyle="--")

    best_t = data.get("metrics", {}).get("best_threshold")
    if best_t is not None:
        ax.axvline(best_t, color="#333", linestyle=":", linewidth=1, alpha=0.7)

    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 vs Threshold")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(data: dict) -> None:
    m = data.get("metrics", {})
    pos_scores = data.get("per_sample_scores", {}).get("positive_scores", [])
    neg_scores = data.get("per_sample_scores", {}).get("negative_scores", [])
    best_t = m.get("best_threshold")

    if not pos_scores or not neg_scores or best_t is None:
        print("Not enough data for confusion matrix.")
        return

    tp = sum(1 for s in pos_scores if s >= best_t)
    fn = sum(1 for s in pos_scores if s < best_t)
    fp = sum(1 for s in neg_scores if s >= best_t)
    tn = sum(1 for s in neg_scores if s < best_t)

    matrix = np.array([[tp, fn], [fp, tn]])
    labels = np.array(
        [
            [f"TP\n{tp}", f"FN\n{fn}"],
            [f"FP\n{fp}", f"TN\n{tn}"],
        ]
    )

    cmap = LinearSegmentedColormap.from_list("", ["#fee", "#2ecc71"])
    _fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(matrix, cmap=cmap, aspect="equal")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, labels[i, j], ha="center", va="center", fontsize=14, fontweight="bold")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Positive", "Predicted Negative"])
    ax.set_yticklabels(["Actual Positive", "Actual Negative"])
    ax.set_title(f"Confusion Matrix (threshold={best_t:.3f})")
    plt.tight_layout()
    plt.show()


def render_full_report(data: dict) -> None:
    render_summary_table(data)
    plot_score_distributions(data)
    plot_roc_curve(data)
    plot_threshold_sweep(data)
    plot_confusion_matrix(data)
