"""Keyword retrieval evaluation on LibriSpeech test-clean."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import BertTokenizer

from src.common.config import load_config
from src.glclap.data.dataset import CombinedLibriSpeechDataset
from src.glclap.inference.retrieve import retrieve_keywords
from src.glclap.models.glclap import GLCLAPModel, build_glclap_model

ENGLISH_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "can",
        "could",
        "i",
        "me",
        "my",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "it",
        "its",
        "they",
        "them",
        "their",
        "this",
        "that",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "not",
        "no",
        "nor",
        "so",
        "as",
        "up",
        "out",
        "about",
        "into",
        "than",
        "then",
        "there",
        "here",
        "when",
        "where",
        "how",
        "all",
        "each",
        "every",
        "both",
        "few",
        "more",
        "most",
        "some",
        "any",
        "just",
        "very",
        "too",
        "also",
        "only",
        "own",
        "same",
        "other",
    }
)


def _is_content_word(word: str) -> bool:
    return len(word) >= 3 and word not in ENGLISH_STOP_WORDS


def _load_checkpoint_for_eval(
    checkpoint_path: str | Path,
    model: GLCLAPModel,
    device: str,
) -> dict:
    payload = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    if "projection_heads_state_dict" in payload:
        model.projection_heads.load_state_dict(payload["projection_heads_state_dict"])
    else:
        model.load_state_dict(payload["model_state_dict"])
    loss_state = payload.get("loss_state_dict")
    if loss_state and "temperature_module.log_temperature" in loss_state:
        print(
            f"Temperature from checkpoint: {torch.exp(loss_state['temperature_module.log_temperature']).item():.4f}"
        )
    training_state = payload.get("training_state", {})
    print(f"Checkpoint epoch: {training_state.get('current_epoch', '?')}")
    print(f"Best val loss: {training_state.get('best_validation_loss', '?')}")
    return payload


def _build_keyword_set(
    transcript: str,
    speaker_id: int,
    speaker_transcripts: dict[int, list[str]],
    num_positive: int,
    num_negative: int,
    rng: random.Random,
    negative_source: str = "other-speaker",
) -> tuple[list[str], list[bool]]:
    words = transcript.split()
    content_words = [w for w in set(words) if _is_content_word(w)]
    if not content_words:
        return [], []

    rng.shuffle(content_words)
    positives = content_words[:num_positive]

    positive_set = set(words)
    negative_pool: set[str] = set()

    if negative_source == "same-speaker":
        for other_transcript in speaker_transcripts.get(speaker_id, []):
            for word in other_transcript.split():
                if _is_content_word(word) and word not in positive_set:
                    negative_pool.add(word)
        if len(negative_pool) < num_negative:
            other_speaker_ids = [sid for sid in speaker_transcripts if sid != speaker_id]
            rng.shuffle(other_speaker_ids)
            for sid in other_speaker_ids:
                for other_transcript in speaker_transcripts[sid]:
                    for word in other_transcript.split():
                        if _is_content_word(word) and word not in positive_set:
                            negative_pool.add(word)
                if len(negative_pool) >= num_negative * 3:
                    break
    else:
        other_speaker_ids = [sid for sid in speaker_transcripts if sid != speaker_id]
        rng.shuffle(other_speaker_ids)
        for sid in other_speaker_ids:
            for other_transcript in speaker_transcripts[sid]:
                for word in other_transcript.split():
                    if _is_content_word(word) and word not in positive_set:
                        negative_pool.add(word)
            if len(negative_pool) >= num_negative * 3:
                break

    negatives = rng.sample(sorted(negative_pool), min(num_negative, len(negative_pool)))

    keywords = positives + negatives
    labels = [True] * len(positives) + [False] * len(negatives)
    combined = list(zip(keywords, labels, strict=False))
    rng.shuffle(combined)
    keywords, labels = zip(*combined, strict=False) if combined else ([], [])
    return list(keywords), list(labels)


def run_eval(
    config_path: str,
    checkpoint_path: str,
    num_samples: int = 0,
    num_positive: int = 3,
    num_negative: int = 12,
    threshold: float = 0.5,
    device: str = "cpu",
    seed: int = 42,
    model_tag: str = "unknown",
    output_json: str | None = None,
    min_audio_seconds: float = 10.0,
    negative_source: str = "other-speaker",
) -> dict[str, float]:
    config = load_config(config_path)
    config.setdefault("model", {})["local_files_only"] = True

    print(f"Building model on {device}...")
    model = build_glclap_model(config)
    print(f"Loading checkpoint: {checkpoint_path}")
    payload = _load_checkpoint_for_eval(checkpoint_path, model, device)
    model = model.to(device)
    model.eval()

    training_state = payload.get("training_state", {})
    saved_config = payload.get("config", {})
    loss_state = payload.get("loss_state_dict", {})
    temperature = None
    if "temperature_module.log_temperature" in loss_state:
        temperature = float(torch.exp(loss_state["temperature_module.log_temperature"]).item())

    tokenizer = BertTokenizer.from_pretrained(
        model.text_encoder.model_name,
        local_files_only=True,
    )

    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    data_root = paths_cfg.get("data_root", "data/librispeech")
    test_split = str(data_cfg.get("test_split", "test-clean"))
    sample_rate = int(data_cfg.get("sample_rate", 16000))

    print(f"Loading {test_split}...")
    dataset = CombinedLibriSpeechDataset(
        root=data_root, splits=[test_split], sample_rate=sample_rate
    )
    print(f"Loaded {len(dataset)} test samples.")

    min_frames = int(min_audio_seconds * sample_rate)
    eligible_indices = [
        i for i in range(len(dataset)) if dataset._items[i].audio_num_frames >= min_frames
    ]
    print(f"Samples >= {min_audio_seconds}s: {len(eligible_indices)} / {len(dataset)}")

    rng = random.Random(seed)
    rng.shuffle(eligible_indices)
    if num_samples > 0:
        eligible_indices = eligible_indices[:num_samples]

    speaker_transcripts: dict[int, list[str]] = {}
    for item in dataset._items:
        speaker_transcripts.setdefault(item.speaker_id, []).append(item.transcript.lower())

    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0
    total_samples = 0
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    latencies: list[float] = []

    print(
        f"\nEvaluating {len(eligible_indices)} samples (threshold={threshold}, negatives={negative_source})...\n"
    )

    for eval_idx, dataset_idx in enumerate(eligible_indices):
        sample = dataset[dataset_idx]
        keywords, labels = _build_keyword_set(
            sample.transcript,
            sample.speaker_id,
            speaker_transcripts,
            num_positive=num_positive,
            num_negative=num_negative,
            rng=rng,
            negative_source=negative_source,
        )
        if not keywords:
            continue

        tokenized = tokenizer(
            keywords, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        keyword_ids = tokenized["input_ids"].to(device)
        keyword_mask = tokenized["attention_mask"].to(device)

        audio = sample.waveform.to(device)
        audio_mask = torch.ones(1, audio.shape[-1], dtype=torch.long, device=device)

        output = retrieve_keywords(
            model=model,
            audio_input_values=audio,
            keyword_input_ids=keyword_ids,
            keywords=keywords,
            audio_attention_mask=audio_mask,
            keyword_attention_mask=keyword_mask,
            threshold=threshold,
            return_best_frame_index=False,
            return_per_frame_similarity=False,
        )

        label_map = dict(zip(keywords, labels, strict=False))
        for kw_score in output.ranked_keywords:
            is_positive = label_map[kw_score.keyword]
            if is_positive:
                positive_scores.append(kw_score.score)
                if kw_score.hit:
                    true_positives += 1
                else:
                    false_negatives += 1
            else:
                negative_scores.append(kw_score.score)
                if kw_score.hit:
                    false_positives += 1
                else:
                    true_negatives += 1

        if output.latency_seconds:
            latencies.append(output.latency_seconds)

        total_samples += 1
        if (eval_idx + 1) % 20 == 0:
            acc = (true_positives + true_negatives) / max(
                1, true_positives + true_negatives + false_positives + false_negatives
            )
            print(
                f"  [{eval_idx + 1}/{len(eligible_indices)}] accuracy={acc:.3f} tp={true_positives} fp={false_positives} tn={true_negatives} fn={false_negatives}"
            )

    total_predictions = true_positives + true_negatives + false_positives + false_negatives
    accuracy = (true_positives + true_negatives) / max(1, total_predictions)
    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)

    avg_positive_score = sum(positive_scores) / max(1, len(positive_scores))
    avg_negative_score = sum(negative_scores) / max(1, len(negative_scores))
    score_gap = avg_positive_score - avg_negative_score

    avg_latency = sum(latencies) / max(1, len(latencies))

    print(f"\n{'=' * 60}")
    print("RETRIEVAL EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"Model tag:            {model_tag}")
    print(f"Samples evaluated:    {total_samples}")
    print(f"Total predictions:    {total_predictions}")
    print(f"Threshold:            {threshold}")
    print(f"Min audio seconds:    {min_audio_seconds}")
    print("")
    print(f"Accuracy:             {accuracy:.4f}")
    print(f"Precision:            {precision:.4f}")
    print(f"Recall:               {recall:.4f}")
    print(f"F1:                   {f1:.4f}")
    print("")
    print(f"True positives:       {true_positives}")
    print(f"False positives:      {false_positives}")
    print(f"True negatives:       {true_negatives}")
    print(f"False negatives:      {false_negatives}")
    print("")
    print(f"Avg positive score:   {avg_positive_score:.4f}")
    print(f"Avg negative score:   {avg_negative_score:.4f}")
    print(f"Score gap (pos-neg):  {score_gap:.4f}")
    print(f"Avg latency:          {avg_latency * 1000:.1f} ms")
    print(f"{'=' * 60}")

    random_accuracy = num_negative / (num_positive + num_negative)
    print(f"\nRandom baseline accuracy (always predict negative): {random_accuracy:.4f}")
    if accuracy > random_accuracy + 0.05:
        print("Model is CLEARLY better than random.")
    elif accuracy > random_accuracy:
        print("Model is slightly better than random.")
    else:
        print("Model is NOT better than random.")

    # --- Threshold sweep ---
    print(f"\n{'=' * 60}")
    print("THRESHOLD SWEEP")
    print(f"{'=' * 60}")

    all_scores = positive_scores + negative_scores
    all_labels = [1] * len(positive_scores) + [0] * len(negative_scores)

    threshold_sweep_data: list[dict] = []
    best_f1 = 0.0
    best_threshold = 0.0
    best_row = ""
    auc = 0.0

    if all_scores:
        score_min = min(all_scores)
        score_max = max(all_scores)
        print(f"Score range: [{score_min:.4f}, {score_max:.4f}]")
        print(
            f"{'Threshold':>10} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'TP':>6} {'FP':>6} {'TN':>6} {'FN':>6}"
        )

        thresholds = sorted(
            set(
                [round(score_min + i * (score_max - score_min) / 20, 4) for i in range(21)]
                + [round(score_min - 0.01, 4), round(score_max + 0.01, 4)]
            )
        )

        for t in thresholds:
            tp = sum(1 for s, l in zip(all_scores, all_labels, strict=False) if s >= t and l == 1)
            fp = sum(1 for s, l in zip(all_scores, all_labels, strict=False) if s >= t and l == 0)
            tn = sum(1 for s, l in zip(all_scores, all_labels, strict=False) if s < t and l == 0)
            fn = sum(1 for s, l in zip(all_scores, all_labels, strict=False) if s < t and l == 1)
            total = tp + fp + tn + fn
            acc = (tp + tn) / max(1, total)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1_val = 2 * prec * rec / max(1e-8, prec + rec)
            row = f"{t:>10.4f} {acc:>8.4f} {prec:>8.4f} {rec:>8.4f} {f1_val:>8.4f} {tp:>6} {fp:>6} {tn:>6} {fn:>6}"
            print(row)
            threshold_sweep_data.append(
                {
                    "threshold": round(t, 4),
                    "accuracy": round(acc, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1_val, 4),
                }
            )
            if f1_val > best_f1:
                best_f1 = f1_val
                best_threshold = t
                best_row = row

        print(f"\nBest F1: {best_f1:.4f} at threshold={best_threshold:.4f}")
        print(f"  {best_row}")

        # --- AUC-ROC (trapezoidal) ---
        scored = sorted(zip(all_scores, all_labels, strict=False), key=lambda x: -x[0])
        n_pos = sum(all_labels)
        n_neg = len(all_labels) - n_pos
        tp_count = 0
        fp_count = 0
        prev_tpr = 0.0
        prev_fpr = 0.0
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

        print(f"\nAUC-ROC: {auc:.4f}  (random=0.5)")
        if auc > 0.7:
            print("Model has CLEAR discriminative ability.")
        elif auc > 0.55:
            print("Model has SOME discriminative ability.")
        else:
            print("Model has WEAK discriminative ability.")

    # --- JSON output ---
    if output_json:
        training_cfg = saved_config.get("training", {})
        result = {
            "model_tag": model_tag,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "training_config": {
                "epochs_trained": training_state.get("current_epoch", None),
                "best_val_loss": training_state.get("best_validation_loss", None),
                "batch_size": training_cfg.get("batch_size", None),
                "effective_batch_size": training_cfg.get("effective_batch_size", None),
                "learning_rate": training_cfg.get("learning_rate", None),
                "weight_decay": training_cfg.get("weight_decay", None),
                "warmup_steps": training_cfg.get("warmup_steps", None),
                "scheduler": training_cfg.get("scheduler", None),
                "freeze_audio": saved_config.get("model", {}).get("freeze_audio_encoder", None),
                "freeze_text": saved_config.get("model", {}).get("freeze_text_encoder", None),
                "projection_dim": saved_config.get("model", {}).get("projection_dim", None),
                "temperature": temperature,
            },
            "eval_config": {
                "split": test_split,
                "num_samples_evaluated": total_samples,
                "num_samples_eligible": len(eligible_indices),
                "num_positive": num_positive,
                "num_negative": num_negative,
                "negative_source": negative_source,
                "min_audio_seconds": min_audio_seconds,
                "seed": seed,
            },
            "metrics": {
                "accuracy": round(accuracy, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "auc_roc": round(auc, 4) if all_scores else None,
                "best_threshold": round(best_threshold, 4) if all_scores else None,
                "best_f1": round(best_f1, 4) if all_scores else None,
                "avg_positive_score": round(avg_positive_score, 4),
                "avg_negative_score": round(avg_negative_score, 4),
                "score_gap": round(score_gap, 4),
                "avg_latency_ms": round(avg_latency * 1000, 1),
            },
            "threshold_sweep": threshold_sweep_data,
            "per_sample_scores": {
                "positive_scores": [round(s, 4) for s in positive_scores],
                "negative_scores": [round(s, 4) for s in negative_scores],
            },
        }
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2))
        print(f"\nResults saved to: {output_json}")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_positive_score": avg_positive_score,
        "avg_negative_score": avg_negative_score,
        "score_gap": score_gap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate keyword retrieval on test-clean.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-tag", default="unknown")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--num-samples", type=int, default=0, help="0 = all eligible samples")
    parser.add_argument("--num-positive", type=int, default=3)
    parser.add_argument("--num-negative", type=int, default=12)
    parser.add_argument("--min-audio-seconds", type=float, default=10.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--negative-source",
        default="other-speaker",
        choices=["other-speaker", "same-speaker"],
        help="Source of negative keywords: other-speaker or same-speaker",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    run_eval(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        num_samples=args.num_samples,
        num_positive=args.num_positive,
        num_negative=args.num_negative,
        threshold=args.threshold,
        device=device,
        seed=args.seed,
        model_tag=args.model_tag,
        output_json=args.output_json,
        min_audio_seconds=args.min_audio_seconds,
        negative_source=args.negative_source,
    )


if __name__ == "__main__":
    main()
