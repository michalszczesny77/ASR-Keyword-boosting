"""Phase 1 mini-experiment: top-K vs threshold sweep for GLCLAP retrieval.

Decides the keyword retrieval mode and threshold for a full ASR evaluation run.

Stratified sample of N=500 TED-LIUM utterances (zero / one / 2+ keywords),
audio forwarded once through GLCLAP per utterance, then a sweep over
top_k = {5, 10, 20, 50} and threshold = {0.1, ..., 0.9} computes Recall,
Precision, F1 against oracle keywords per setting. Argmax F1 wins.

Outputs JSON consumed by Phase 4 plotting + decision notebook.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TOP_K = [5, 10, 20, 50]
DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

DATASET_CHOICES = ("tedlium", "earnings22")


_TED_MARKERS_PATTERN = re.compile(r"<unk>|\(\([^)]*\)\)|\{[^}]*\}|\[[^\]]*\]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def _clean_text(text: str) -> str:
    text = text.lower()
    text = _TED_MARKERS_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def _lemmatize_texts(texts: Sequence[str], nlp: Any) -> list[set[str]]:
    out: list[set[str]] = []
    for doc in nlp.pipe(list(texts), batch_size=64):
        lemmas: set[str] = set()
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            lemma = token.lemma_.lower().strip()
            if lemma:
                lemmas.add(lemma)
        out.append(lemmas)
    return out


def _stratify_indices(
    oracle_counts: Sequence[int],
    n_samples: int,
    seed: int,
) -> list[int]:
    """Pick utterance indices stratified by oracle keyword count (0, 1, 2+).

    ~33% per bucket. If a bucket is short, draw from the next bucket greedily.
    """
    zero, one, many = [], [], []
    for idx, count in enumerate(oracle_counts):
        if count == 0:
            zero.append(idx)
        elif count == 1:
            one.append(idx)
        else:
            many.append(idx)

    rng = random.Random(seed)
    rng.shuffle(zero)
    rng.shuffle(one)
    rng.shuffle(many)

    per_bucket = n_samples // 3
    picks: list[int] = []
    picks.extend(zero[:per_bucket])
    picks.extend(one[:per_bucket])
    picks.extend(many[: n_samples - 2 * per_bucket])

    if len(picks) < n_samples:
        leftover = [i for i in zero[per_bucket:] + one[per_bucket:] + many[per_bucket:]]
        rng.shuffle(leftover)
        picks.extend(leftover[: n_samples - len(picks)])

    rng.shuffle(picks)
    return picks


def stratified_sample(
    parquet_dir: str,
    keywords_lemmas: set[str],
    n_samples: int = 500,
    seed: int = 42,
    min_audio_seconds: float = 1.0,
    max_audio_seconds: float = 30.0,
) -> list[dict]:
    """Stratified sample of TED-LIUM utterances by oracle keyword count.

    Buckets: 0 / 1 / >=2 keywordsmatching, ~equal share.
    Returns dicts: {sample_id, audio_array, sample_rate, ref_text, oracle_kw_lemmas}.
    """

    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError("spaCy required - install en_core_web_md") from exc
    try:
        from datasets import load_dataset  # noqa: F401  (availability guard only)
    except ImportError as exc:
        raise RuntimeError("datasets required") from exc

    try:
        nlp = spacy.load("en_core_web_md")
    except OSError:
        nlp = spacy.load("en_core_web_sm")

    parquet_files = sorted(str(p) for p in Path(parquet_dir).rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files under {parquet_dir}")

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow required") from exc

    id_fields = ("id", "segment_id", "utt_id", "utterance_id")
    text_fields = ("text", "transcript", "transcription", "sentence")

    print(
        f"Pass 1: scanning {len(parquet_files)} parquet shards for text+id (no audio decode)...",
        flush=True,
    )
    metadata: list[dict] = []
    for shard_i, pf in enumerate(parquet_files):
        pq_meta = pq.ParquetFile(pf)
        cols = pq_meta.schema.names
        text_col = next((c for c in text_fields if c in cols), None)
        id_col = next((c for c in id_fields if c in cols), None)
        if text_col is None:
            continue
        read_cols = [text_col] + ([id_col] if id_col else [])
        table = pq.read_table(pf, columns=read_cols)
        texts = table.column(text_col).to_pylist()
        ids = table.column(id_col).to_pylist() if id_col else [None] * len(texts)
        for row_i, (txt, raw_id) in enumerate(zip(texts, ids, strict=False)):
            if not txt:
                continue
            metadata.append(
                {
                    "shard_idx": shard_i,
                    "row_in_shard": row_i,
                    "sample_id": str(raw_id) if raw_id else f"shard{shard_i}_row{row_i}",
                    "ref_text": str(txt),
                }
            )
        if (shard_i + 1) % 10 == 0:
            print(
                f"  pass1 shard {shard_i + 1}/{len(parquet_files)} ({len(metadata)} candidates)",
                flush=True,
            )

    print(f"Pass 1 done: {len(metadata)} text-only candidates", flush=True)

    cleaned_texts = [_clean_text(m["ref_text"]) for m in metadata]
    print("Lemmatizing transcripts...", flush=True)
    all_lemmas = _lemmatize_texts(cleaned_texts, nlp)
    oracle_counts = [len(l & keywords_lemmas) for l in all_lemmas]

    picks = _stratify_indices(oracle_counts, n_samples, seed)
    print(f"Stratified picks: {len(picks)} indices", flush=True)

    print(f"Pass 2: decoding audio for {len(picks)} picked utterances...", flush=True)
    picks_by_shard: dict[int, list[tuple[int, int]]] = {}
    for pick_idx in picks:
        m = metadata[pick_idx]
        picks_by_shard.setdefault(m["shard_idx"], []).append((m["row_in_shard"], pick_idx))

    audio_lookup: dict[int, dict] = {}
    n_shards_no_audio = 0
    n_none = 0
    n_empty_bytes = 0
    n_sf_fail = 0
    n_duration_bad = 0
    first_audio_type: str | None = None
    first_sf_exc: str | None = None
    for shard_i, rows in picks_by_shard.items():
        pf = parquet_files[shard_i]
        schema_names = pq.ParquetFile(pf).schema_arrow.names
        if "audio" not in schema_names:
            n_shards_no_audio += 1
            continue
        audio_table = pq.read_table(pf, columns=["audio"])
        audio_col = audio_table.column("audio")
        for row_in_shard, pick_idx in rows:
            audio_field = audio_col[row_in_shard].as_py()
            if first_audio_type is None:
                first_audio_type = type(audio_field).__name__
                if isinstance(audio_field, dict):
                    first_audio_type += " keys=" + ",".join(sorted(audio_field.keys()))
            if audio_field is None:
                n_none += 1
                continue
            if isinstance(audio_field, dict):
                array_bytes = audio_field.get("bytes")
                sr = int(audio_field.get("sampling_rate") or 16000)
            else:
                array_bytes = audio_field
                sr = 16000
            if not array_bytes:
                n_empty_bytes += 1
                continue
            try:
                import io

                import soundfile as sf

                arr, file_sr = sf.read(io.BytesIO(array_bytes), dtype="float32", always_2d=False)
                if file_sr:
                    sr = int(file_sr)
            except Exception as exc:
                if first_sf_exc is None:
                    first_sf_exc = f"{type(exc).__name__}: {exc}"
                n_sf_fail += 1
                continue
            duration = len(arr) / float(sr) if sr else 0.0
            if duration < min_audio_seconds or duration > max_audio_seconds:
                n_duration_bad += 1
                continue
            audio_lookup[pick_idx] = {"array": arr, "sr": sr, "duration": duration}

    print(
        f"Pass 2 diagnostics: shards_no_audio={n_shards_no_audio} "
        f"none={n_none} empty_bytes={n_empty_bytes} sf_fail={n_sf_fail} "
        f"duration_bad={n_duration_bad} ok={len(audio_lookup)} "
        f"first_audio_type={first_audio_type!r} first_sf_exc={first_sf_exc!r}",
        flush=True,
    )

    selected: list[dict] = []
    for idx in picks:
        m = metadata[idx]
        if idx not in audio_lookup:
            continue
        au = audio_lookup[idx]
        oracle = sorted(all_lemmas[idx] & keywords_lemmas)
        selected.append(
            {
                "sample_id": m["sample_id"],
                "audio_array": au["array"],
                "sample_rate": au["sr"],
                "ref_text": m["ref_text"],
                "oracle_kw_lemmas": oracle,
            }
        )

    n_zero = sum(1 for s in selected if not s["oracle_kw_lemmas"])
    n_one = sum(1 for s in selected if len(s["oracle_kw_lemmas"]) == 1)
    n_many = sum(1 for s in selected if len(s["oracle_kw_lemmas"]) >= 2)
    print(
        f"Stratified sample: zero={n_zero} one={n_one} many={n_many} total={len(selected)}",
        flush=True,
    )
    return selected


def _resolve_earnings22_parquet_dir(
    parquet_dir: str,
    config: str | None,
    split: str,
) -> Path:
    """Resolve `<parquet_dir>/<config>/<split>` (snapshot_download layout).

    Falls back to the given dir if the nested layout is absent, then validates
    that *.parquet shards exist below it.
    """
    base = Path(parquet_dir)
    candidate = base
    if config:
        candidate = candidate / config
    candidate = candidate / split
    if candidate.is_dir() and any(candidate.glob("*.parquet")):
        return candidate
    if any(base.rglob("*.parquet")):
        return base
    raise FileNotFoundError(
        f"no *.parquet shards under {candidate} or {base} "
        f"(expected snapshot_download layout <dir>/{config}/{split}/*.parquet)"
    )


class _Earnings22ParquetRows:
    """Re-iterable view over Earnings-22 parquet shards.

    stratified_sample_earnings22 iterates its dataset TWICE (metadata pass, then
    audio-decode pass), so a one-shot generator would be empty on the second
    pass. This re-reads the shards on every `__iter__`, streaming via iter_batches
    so RAM stays bounded regardless of the 23GB on-disk chunked test set. Mirrors
    src/keyword_biasing/data/earnings22_dataset._iter_parquet_rows: shards sorted
    by filename for deterministic order; the `audio` field stays a {bytes, path}
    dict that the decode loop handles.
    """

    def __init__(
        self,
        parquet_dir: str,
        config: str | None,
        split: str,
        batch_size: int = 64,
    ) -> None:
        shard_dir = _resolve_earnings22_parquet_dir(parquet_dir, config, split)
        files = sorted(str(p) for p in shard_dir.glob("*.parquet"))
        if not files:
            files = sorted(str(p) for p in shard_dir.rglob("*.parquet"))
        self._files = files
        self._batch_size = batch_size

    def __iter__(self) -> Iterator[dict]:
        import pyarrow.parquet as pq

        for fp in self._files:
            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=self._batch_size):
                yield from batch.to_pylist()


def stratified_sample_earnings22(
    earnings22_dir: str | None,
    earnings22_split: str,
    keywords_lemmas: set[str],
    n_samples: int = 500,
    seed: int = 42,
    min_audio_seconds: float = 1.0,
    max_audio_seconds: float = 30.0,
    dataset: Any = None,
    earnings22_hf_path: str = "distil-whisper/earnings22",
    earnings22_config: str | None = "chunked",
    earnings22_parquet_dir: str | None = None,
) -> list[dict]:
    """Stratified sample of Earnings-22 utterances by oracle keyword count.

    Three load paths, in priority order:
      1. `dataset` injected (tests): use the sequence-like fixture directly.
      2. `earnings22_parquet_dir` set (preferred for offline runs): read pre-downloaded
         parquet shards directly via pyarrow, bypassing `datasets.load_dataset`
         (the chunked config can hit a dill `Hasher.hash` TypeError with some datasets versions). Mirrors
         the proven loader in src/keyword_biasing/data/earnings22_dataset.py.
      3. neither: fall back to `datasets.load_dataset` (works for `full`; fails
         for `chunked` due to the dill bug above).

    Returns dicts: {sample_id, audio_array, sample_rate, ref_text, oracle_kw_lemmas}.
    """
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError("spaCy required - install en_core_web_md") from exc

    if dataset is not None:
        ds = dataset
    elif earnings22_parquet_dir:
        ds = _Earnings22ParquetRows(earnings22_parquet_dir, earnings22_config, earnings22_split)
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("datasets required") from exc
        if earnings22_config:
            ds = load_dataset(
                earnings22_hf_path,
                name=earnings22_config,
                split=earnings22_split,
                cache_dir=earnings22_dir,
            )
        else:
            ds = load_dataset(
                earnings22_hf_path,
                split=earnings22_split,
                cache_dir=earnings22_dir,
            )

    try:
        nlp = spacy.load("en_core_web_md")
    except OSError:
        nlp = spacy.load("en_core_web_sm")

    text_fields = ("transcription", "transcript", "text", "sentence", "ref")
    id_fields = ("file_id", "segment_id", "id", "utterance_id", "file")

    print(f"Earnings-22: scanning rows (split={earnings22_split})...", flush=True)
    metadata: list[dict] = []
    for row_i, row in enumerate(ds):
        row_dict = dict(row)
        text_val = None
        for f in text_fields:
            v = row_dict.get(f)
            if v:
                text_val = v
                break
        if not text_val:
            continue
        id_val = None
        for f in id_fields:
            v = row_dict.get(f)
            if v:
                id_val = v
                break
        sample_id = str(id_val) if id_val else f"earnings22_{row_i}"
        metadata.append(
            {
                "row_idx": row_i,
                "sample_id": sample_id,
                "ref_text": str(text_val),
            }
        )

    print(f"Earnings-22: {len(metadata)} text candidates", flush=True)

    cleaned_texts = [_clean_text(m["ref_text"]) for m in metadata]
    print("Lemmatizing transcripts...", flush=True)
    all_lemmas = _lemmatize_texts(cleaned_texts, nlp)
    oracle_counts = [len(l & keywords_lemmas) for l in all_lemmas]

    picks = _stratify_indices(oracle_counts, n_samples, seed)
    print(f"Stratified picks: {len(picks)} indices", flush=True)

    picked_row_idx = {metadata[p]["row_idx"]: p for p in picks}

    audio_lookup: dict[int, dict] = {}
    n_none = 0
    n_duration_bad = 0
    n_decode_fail = 0
    for row_i, row in enumerate(ds):
        if row_i not in picked_row_idx:
            continue
        pick_idx = picked_row_idx[row_i]
        row_dict = dict(row)
        audio_field = row_dict.get("audio")
        if audio_field is None:
            n_none += 1
            continue
        if isinstance(audio_field, dict):
            array = audio_field.get("array")
            sr = int(audio_field.get("sampling_rate") or 16000)
            if array is None and audio_field.get("bytes"):
                try:
                    import io

                    import soundfile as sf

                    array, file_sr = sf.read(
                        io.BytesIO(audio_field["bytes"]),
                        dtype="float32",
                        always_2d=False,
                    )
                    if file_sr:
                        sr = int(file_sr)
                except Exception:
                    n_decode_fail += 1
                    continue
        else:
            n_decode_fail += 1
            continue
        if array is None:
            n_none += 1
            continue
        import numpy as np

        arr = np.asarray(array, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32, copy=False)
        duration = len(arr) / float(sr) if sr else 0.0
        if duration < min_audio_seconds or duration > max_audio_seconds:
            n_duration_bad += 1
            continue
        audio_lookup[pick_idx] = {"array": arr, "sr": sr, "duration": duration}

    print(
        f"Audio decode diagnostics: none={n_none} decode_fail={n_decode_fail} "
        f"duration_bad={n_duration_bad} ok={len(audio_lookup)}",
        flush=True,
    )

    selected: list[dict] = []
    for idx in picks:
        m = metadata[idx]
        if idx not in audio_lookup:
            continue
        au = audio_lookup[idx]
        oracle = sorted(all_lemmas[idx] & keywords_lemmas)
        selected.append(
            {
                "sample_id": m["sample_id"],
                "audio_array": au["array"],
                "sample_rate": au["sr"],
                "ref_text": m["ref_text"],
                "oracle_kw_lemmas": oracle,
            }
        )

    n_zero = sum(1 for s in selected if not s["oracle_kw_lemmas"])
    n_one = sum(1 for s in selected if len(s["oracle_kw_lemmas"]) == 1)
    n_many = sum(1 for s in selected if len(s["oracle_kw_lemmas"]) >= 2)
    print(
        f"Earnings-22 stratified sample: zero={n_zero} one={n_one} many={n_many} "
        f"total={len(selected)}",
        flush=True,
    )
    return selected


def _compute_audio_similarity(
    sample: dict,
    glclap_model: Any,
    keyword_embeddings_device: Any,
    device: str,
) -> Any:
    """Forward audio through GLCLAP, return max-over-frames (local) cosine per keyword.

    `keyword_embeddings_device` must already live on `device` (moved once by caller).
    Scores each keyword by its max cosine over audio frames (the local/frame-level head
    trained on 1-5 word subtexts ~= keywords), identical to
    retrieval.retrieve_per_sample + losses.compute_local_logits. The global pooled head
    (full-transcript-trained) is too coarse for single-keyword discrimination.
    """
    import torch

    audio = torch.as_tensor(sample["audio_array"], dtype=torch.float32).unsqueeze(0).to(device)
    audio_mask = torch.ones(1, audio.shape[-1], dtype=torch.long, device=device)
    with torch.no_grad():
        audio_frames, _, frame_mask = glclap_model.encode_audio(
            audio_input_values=audio,
            audio_attention_mask=audio_mask,
        )
        frame_sims = torch.einsum("btd,qd->bqt", audio_frames, keyword_embeddings_device)
        if frame_mask is not None:
            frame_sims = frame_sims.masked_fill((frame_mask == 0).unsqueeze(1), float("-inf"))
        sim = frame_sims.max(dim=-1).values.squeeze(0).detach().cpu()
    return sim


def _safe_f1(precision: float, recall: float) -> float:
    if precision + recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _per_sample_metrics(
    retrieved_lemmas: set[str],
    oracle_lemmas: set[str],
) -> tuple[float, float, float]:
    """Return (recall, precision, f1) for a single utterance.

    Recall is NaN when oracle is empty (no positives to recall - undefined).
    Precision is 1.0 when retrieved is empty regardless of oracle (no FP).
    """
    if not oracle_lemmas:
        return math.nan, math.nan, math.nan
    recall = len(retrieved_lemmas & oracle_lemmas) / len(oracle_lemmas)
    if not retrieved_lemmas:
        precision = 1.0
    else:
        precision = len(retrieved_lemmas & oracle_lemmas) / len(retrieved_lemmas)
    f1 = _safe_f1(precision, recall)
    return recall, precision, f1


def _aggregate(values: list[float]) -> float:
    clean = [v for v in values if not math.isnan(v)]
    if not clean:
        return float("nan")
    return sum(clean) / len(clean)


def _select_top_k(scores: Any, keyword_lemmas: Sequence[str], k: int) -> set[str]:
    import torch

    if k <= 0 or scores.numel() == 0:
        return set()
    k = min(k, scores.numel())
    top_indices = torch.topk(scores, k=k).indices.tolist()
    return {keyword_lemmas[i] for i in top_indices}


def _select_threshold(
    scores: Any,
    keyword_lemmas: Sequence[str],
    threshold: float,
) -> set[str]:
    if scores.numel() == 0:
        return set()
    mask = (scores >= threshold).nonzero(as_tuple=False).flatten().tolist()
    return {keyword_lemmas[i] for i in mask}


def run_sweep(
    samples: list[dict],
    glclap_model: Any,
    keywords: list[dict],
    keyword_embeddings: Any,
    top_k_values: list[int] | None = None,
    threshold_values: list[float] | None = None,
    device: str = "cpu",
) -> dict:
    """For each utterance, compute similarity then sweep top-K and threshold."""

    top_k_values = top_k_values or DEFAULT_TOP_K
    threshold_values = threshold_values or DEFAULT_THRESHOLDS

    keyword_lemmas = [kw["lemma"] for kw in keywords]

    keyword_embeddings_device = keyword_embeddings.to(device)

    per_sample_scores: list[Any] = []
    per_sample_oracle: list[set[str]] = []
    for i, sample in enumerate(samples):
        if (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(samples)}", flush=True)
        scores = _compute_audio_similarity(
            sample=sample,
            glclap_model=glclap_model,
            keyword_embeddings_device=keyword_embeddings_device,
            device=device,
        )
        per_sample_scores.append(scores)
        per_sample_oracle.append(set(sample["oracle_kw_lemmas"]))

    settings: list[dict] = []

    for k in top_k_values:
        recalls, precisions, f1s = [], [], []
        n_zero = 0
        n_with = 0
        for scores, oracle in zip(per_sample_scores, per_sample_oracle, strict=False):
            retrieved = _select_top_k(scores, keyword_lemmas, k)
            recall, precision, f1 = _per_sample_metrics(retrieved, oracle)
            recalls.append(recall)
            precisions.append(precision)
            f1s.append(f1)
            if not oracle:
                n_zero += 1
            else:
                n_with += 1
        settings.append(
            {
                "mode": "top_k",
                "value": k,
                "recall": _aggregate(recalls),
                "precision": _aggregate(precisions),
                "f1": _aggregate(f1s),
                "n_samples_zero_kw": n_zero,
                "n_samples_with_kw": n_with,
            }
        )

    for t in threshold_values:
        recalls, precisions, f1s = [], [], []
        n_zero = 0
        n_with = 0
        for scores, oracle in zip(per_sample_scores, per_sample_oracle, strict=False):
            retrieved = _select_threshold(scores, keyword_lemmas, t)
            recall, precision, f1 = _per_sample_metrics(retrieved, oracle)
            recalls.append(recall)
            precisions.append(precision)
            f1s.append(f1)
            if not oracle:
                n_zero += 1
            else:
                n_with += 1
        settings.append(
            {
                "mode": "threshold",
                "value": t,
                "recall": _aggregate(recalls),
                "precision": _aggregate(precisions),
                "f1": _aggregate(f1s),
                "n_samples_zero_kw": n_zero,
                "n_samples_with_kw": n_with,
            }
        )

    return {"settings": settings, "n_samples": len(samples), "n_keywords": len(keywords)}


def _select_keyword_subset(keywords: list[dict], max_n: int) -> list[dict]:
    if max_n <= 0 or len(keywords) <= max_n:
        return list(keywords)
    return sorted(keywords, key=lambda k: k.get("score", 0.0), reverse=True)[:max_n]


def _load_glclap(checkpoint_path: str, config_path: str | None, device: str):
    import torch

    from src.common.config import load_config
    from src.glclap.models.glclap import build_glclap_model

    if config_path is None:
        config_path = "configs/glclap/base/unfrozen_base_mvp.yaml"
    config = load_config(config_path)
    config.setdefault("model", {})
    model = build_glclap_model(config)
    payload = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    if "projection_heads_state_dict" in payload:
        model.projection_heads.load_state_dict(payload["projection_heads_state_dict"])
    else:
        model.load_state_dict(payload["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, config


def _parse_csv_ints(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _parse_csv_floats(spec: str) -> list[float]:
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 1 mini-experiment: top-K vs threshold.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--keywords", required=True, help="Path to keywords.json")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CHOICES),
        default="tedlium",
        help="Source dataset. tedlium uses --tedlium-dir; earnings22 uses HF.",
    )
    parser.add_argument("--tedlium-dir", default=None, help="TED-LIUM 3 parquet dir")
    parser.add_argument(
        "--earnings22-dir",
        default=None,
        help="HF cache dir for Earnings-22 (e.g. $HOME/data/earnings22).",
    )
    parser.add_argument(
        "--earnings22-split",
        default="test",
        choices=["train", "validation", "test"],
        help="HF split for Earnings-22 (only `test` exists on the parquet mirror).",
    )
    parser.add_argument(
        "--earnings22-hf-path",
        default="distil-whisper/earnings22",
        help="HF dataset path for Earnings-22 (parquet mirror).",
    )
    parser.add_argument(
        "--earnings22-config",
        default="chunked",
        help="HF config: `chunked` (57k segments) or `full` (125 long-form).",
    )
    parser.add_argument(
        "--earnings22-parquet-dir",
        default=None,
        help="Local dir with pre-downloaded parquet shards from "
        "snapshot_download(revision='refs/convert/parquet'). When set, bypasses "
        "datasets.load_dataset (chunked config can hit a dill fingerprint bug). "
        "Layout expected: <dir>/<config>/<split>/*.parquet.",
    )
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--config", default=None, help="GLCLAP YAML config")
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--top-k", default="5,10,20,50")
    parser.add_argument("--threshold", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--keyword-subset-size", type=int, default=1000)
    parser.add_argument("--min-audio-seconds", type=float, default=1.0)
    parser.add_argument("--max-audio-seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def cli(argv: Sequence[str] | None = None) -> dict:
    args = build_arg_parser().parse_args(argv)

    import torch
    from transformers import BertTokenizer

    from src.keyword_biasing.inference.retrieval import compute_keyword_embeddings

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    with Path(args.keywords).open("r", encoding="utf-8") as handle:
        kw_payload = json.load(handle)
    all_keywords = kw_payload["keywords"]
    print(f"Loaded {len(all_keywords)} keywords from {args.keywords}", flush=True)

    keywords_subset = _select_keyword_subset(all_keywords, args.keyword_subset_size)
    print(f"Using subset of {len(keywords_subset)} keywords", flush=True)
    keyword_lemmas_set = {kw["lemma"] for kw in keywords_subset}

    print("Loading GLCLAP model...", flush=True)
    glclap_model, config = _load_glclap(args.checkpoint, args.config, device)

    tokenizer = BertTokenizer.from_pretrained(
        glclap_model.text_encoder.model_name,
        local_files_only=bool(config.get("model", {}).get("local_files_only", False)),
    )

    print("Computing keyword embeddings (cached)...", flush=True)
    surface_forms = [kw.get("surface_top") or kw["lemma"] for kw in keywords_subset]
    keyword_embeddings = compute_keyword_embeddings(
        surface_forms,
        glclap_model,
        tokenizer,
        device=device,
    )
    print(f"Keyword embeddings: {tuple(keyword_embeddings.shape)}", flush=True)

    print(f"Stratified sampling (dataset={args.dataset})...", flush=True)
    if args.dataset == "tedlium":
        if not args.tedlium_dir:
            raise ValueError("--dataset tedlium requires --tedlium-dir.")
        samples = stratified_sample(
            parquet_dir=args.tedlium_dir,
            keywords_lemmas=keyword_lemmas_set,
            n_samples=args.n_samples,
            seed=args.seed,
            min_audio_seconds=args.min_audio_seconds,
            max_audio_seconds=args.max_audio_seconds,
        )
    elif args.dataset == "earnings22":
        samples = stratified_sample_earnings22(
            earnings22_dir=args.earnings22_dir,
            earnings22_split=args.earnings22_split,
            keywords_lemmas=keyword_lemmas_set,
            n_samples=args.n_samples,
            seed=args.seed,
            min_audio_seconds=args.min_audio_seconds,
            max_audio_seconds=args.max_audio_seconds,
            earnings22_hf_path=args.earnings22_hf_path,
            earnings22_config=args.earnings22_config,
            earnings22_parquet_dir=args.earnings22_parquet_dir,
        )
    else:
        raise ValueError(f"unknown dataset: {args.dataset!r}")

    top_k_values = _parse_csv_ints(args.top_k)
    threshold_values = _parse_csv_floats(args.threshold)

    print("Running sweep...", flush=True)
    sweep = run_sweep(
        samples=samples,
        glclap_model=glclap_model,
        keywords=keywords_subset,
        keyword_embeddings=keyword_embeddings,
        top_k_values=top_k_values,
        threshold_values=threshold_values,
        device=device,
    )

    best_setting = max(
        (s for s in sweep["settings"] if not math.isnan(s["f1"])),
        key=lambda s: s["f1"],
        default=None,
    )

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "config": {
            "dataset": args.dataset,
            "n_samples": args.n_samples,
            "top_k_values": top_k_values,
            "threshold_values": threshold_values,
            "keyword_subset_size": len(keywords_subset),
            "min_audio_seconds": args.min_audio_seconds,
            "max_audio_seconds": args.max_audio_seconds,
            "seed": args.seed,
        },
        "n_samples_effective": sweep["n_samples"],
        "n_keywords_effective": sweep["n_keywords"],
        "settings": sweep["settings"],
        "best_setting": best_setting,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out_path}", flush=True)
    if best_setting:
        print(
            f"Best F1: {best_setting['f1']:.4f} via mode={best_setting['mode']} "
            f"value={best_setting['value']}",
            flush=True,
        )
    return result


if __name__ == "__main__":
    cli()
