"""ASR inference orchestrator over (model, prompt-config) pairs.

Reads TED-LIUM 3 (parquet, audio as bytes) + keyword list, builds per-sample
prompt according to --prompt-config (no_prompt | random | oracle | glclap),
runs the ASR backend, emits one JSONL line per utterance.

Resume: if --output JSONL exists, sample_ids already present are skipped.
Output is flushed after each line so partial runs are usable for compute_metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.config import load_config
from src.keyword_biasing.data.extract_keywords import transcript_keys
from src.keyword_biasing.inference.prompt_builder import build_whisper_prompt

MODEL_TAGS = {
    "whisper": "whisper-large-v3",
}

PROMPT_CONFIGS = ("no_prompt", "random", "oracle", "glclap")
DATASET_CHOICES = ("tedlium", "earnings22")

WHISPER_HALLUCINATION_PATTERNS = (
    re.compile(r"^\s*$"),
    re.compile(r"^\s*♪+\s*$"),
    re.compile(r"transcription by eso", re.IGNORECASE),
    re.compile(r"subtitles? by amara\.org", re.IGNORECASE),
    re.compile(r"thank(s| you)? for watching", re.IGNORECASE),
    re.compile(r"^\s*\(music\)\s*$", re.IGNORECASE),
    re.compile(r"^\s*\[music\]\s*$", re.IGNORECASE),
)


@dataclass
class GLCLAPContext:
    model: Any
    keyword_surface_forms: list[str]
    keyword_embeddings: Any
    mode: str
    top_k: int | None
    threshold: float | None
    sample_rate: int
    device: str


def _is_whisper_hallucination(text: str) -> bool:
    if text is None:
        return True
    t = text.strip()
    if not t:
        return True
    for pat in WHISPER_HALLUCINATION_PATTERNS:
        if pat.search(t):
            return True
    # Repetition-loop backstop: temperature=0 decodes sometimes loop a short
    # phrase (e.g. "liabilities separation" x N), esp. when biased by the prompt.
    # The backend temperature-fallback recovers most; this catches the residue.
    words = t.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.25:
        return True
    return False


def load_keywords(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    return list(payload["keywords"])


def lemma_to_surface(keywords: list[dict]) -> dict[str, str]:
    return {kw["lemma"]: kw.get("surface_top", kw["lemma"]) for kw in keywords}


def lemma_set(keywords: list[dict]) -> set[str]:
    return {kw["lemma"] for kw in keywords}


def _per_sample_seed(global_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{global_seed}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def select_random_keywords(
    lemma_surface: dict[str, str],
    k: int,
    sample_id: str,
    global_seed: int,
) -> list[str]:
    if k <= 0 or not lemma_surface:
        return []
    rng = random.Random(_per_sample_seed(global_seed, sample_id))
    lemmas = sorted(lemma_surface.keys())
    chosen = rng.sample(lemmas, k=min(k, len(lemmas)))
    return [lemma_surface[lem] for lem in chosen]


def select_oracle_keywords(
    lemma_surface: dict[str, str],
    transcript: str,
) -> list[str]:
    """Pick KL keywords whose surface key occurs in the transcript.

    Oracle = perfect retrieval from the KL: inject exactly the KL words actually
    spoken. Matching uses the SAME surface tokenization the KL was built with
    (`transcript_keys`), so surface-based KL keys line up with transcript tokens.
    No lemmatization - the KL stores one surface form per word.
    """
    if not lemma_surface:
        return []
    keys_in_transcript = transcript_keys(transcript)
    matched = sorted(lem for lem in lemma_surface if lem in keys_in_transcript)
    return [lemma_surface[lem] for lem in matched]


def select_glclap_keywords(
    glclap_context: GLCLAPContext,
    audio_array: Any,
) -> list[str]:
    from src.keyword_biasing.inference.retrieval import retrieve_per_sample

    return retrieve_per_sample(
        audio_array,
        glclap_context.keyword_surface_forms,
        glclap_context.keyword_embeddings,
        glclap_context.model,
        mode=glclap_context.mode,
        top_k=glclap_context.top_k,
        threshold=glclap_context.threshold,
        sample_rate=glclap_context.sample_rate,
        device=glclap_context.device,
    )


def build_prompt_keywords(
    config: str,
    *,
    lemma_surface: dict[str, str],
    sample_id: str,
    transcript: str,
    random_k: int,
    global_seed: int,
    audio_array: Any = None,
    glclap_context: GLCLAPContext | None = None,
) -> list[str]:
    if config == "no_prompt":
        return []
    if config == "random":
        return select_random_keywords(lemma_surface, random_k, sample_id, global_seed)
    if config == "oracle":
        return select_oracle_keywords(lemma_surface, transcript)
    if config == "glclap":
        if glclap_context is None:
            raise ValueError(
                "glclap prompt config requires glclap_context (load checkpoint + embeddings first)."
            )
        if audio_array is None:
            raise ValueError("glclap prompt config requires the decoded audio_array.")
        return select_glclap_keywords(glclap_context, audio_array)
    raise ValueError(f"unknown prompt config: {config!r}")


def format_prompt_for_backend(model: str, keywords: list[str]) -> str | list[str] | None:
    if not keywords:
        return None
    if model == "whisper":
        return build_whisper_prompt(keywords)
    raise ValueError(f"unknown model: {model!r}")


def decode_audio_bytes(blob: bytes) -> tuple[Any, int]:
    import numpy as np
    import soundfile as sf

    array, sample_rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
    if array.ndim > 1:
        array = array.mean(axis=1).astype(np.float32, copy=False)
    return array, int(sample_rate)


def iter_tedlium_parquets(tedlium_dir: Path) -> Iterator[Path]:
    candidates = sorted(tedlium_dir.rglob("*.parquet"))
    if not candidates:
        raise FileNotFoundError(f"no .parquet files under {tedlium_dir}")
    yield from candidates


def iter_dataset_samples(
    *,
    dataset: str,
    tedlium_dir: Path | None = None,
    earnings22_hf_path: str = "distil-whisper/earnings22",
    earnings22_split: str = "test",
    earnings22_cache_dir: str | None = None,
    earnings22_config: str | None = "chunked",
    earnings22_parquet_dir: str | Path | None = None,
) -> Iterator[dict]:
    """Dispatch to the right per-dataset iterator. Both yield identical schema."""
    if dataset == "tedlium":
        if tedlium_dir is None:
            raise ValueError("dataset=tedlium requires --tedlium-dir.")
        return iter_tedlium_samples(tedlium_dir)
    if dataset == "earnings22":
        from src.keyword_biasing.data.earnings22_dataset import iter_earnings22_samples

        return iter_earnings22_samples(
            hf_path=earnings22_hf_path,
            split=earnings22_split,
            cache_dir=earnings22_cache_dir,
            config=earnings22_config,
            parquet_dir=earnings22_parquet_dir,
        )
    raise ValueError(f"unknown dataset: {dataset!r} (choices: {DATASET_CHOICES})")


def iter_tedlium_samples(tedlium_dir: Path) -> Iterator[dict]:
    import pyarrow.parquet as pq

    skipped_nonspeech = 0
    for parquet_path in iter_tedlium_parquets(tedlium_dir):
        table = pq.read_table(parquet_path)
        cols = {name: table.column(name).to_pylist() for name in table.column_names}
        n = table.num_rows
        shard_rows: list[dict] = []
        for i in range(n):
            row = {name: cols[name][i] for name in cols}
            normalized = _normalize_row(row, parquet_path)
            ref_stripped = normalized["ref"].strip().lower()
            if ref_stripped == "ignore_time_segment_in_scoring":
                skipped_nonspeech += 1
                continue
            shard_rows.append(normalized)
        shard_rows.sort(key=lambda r: r["sample_id"])
        yield from shard_rows
    if skipped_nonspeech:
        print(
            f"iter_tedlium_samples: skipped {skipped_nonspeech} rows with "
            "ref='ignore_time_segment_in_scoring' (TED-LIUM non-speech segments)"
        )


def _normalize_row(row: dict, parquet_path: Path) -> dict:
    sample_id = row.get("id") or row.get("sample_id") or row.get("utterance_id")
    if sample_id is None:
        raise KeyError(f"row in {parquet_path} missing id field")

    audio_field = row.get("audio")
    if isinstance(audio_field, dict):
        audio_bytes = audio_field.get("bytes")
        sample_rate = audio_field.get("sampling_rate")
    else:
        audio_bytes = audio_field
        sample_rate = row.get("sampling_rate")

    ref = row.get("text") or row.get("transcript") or row.get("ref") or ""
    speaker_id = row.get("speaker_id") or row.get("speaker") or ""

    return {
        "sample_id": str(sample_id),
        "audio_bytes": audio_bytes,
        "audio_sample_rate": int(sample_rate) if sample_rate else None,
        "ref": str(ref),
        "speaker_id": str(speaker_id),
    }


def collect_processed_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    ids: set[str] = set()
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = row.get("sample_id")
            if sid:
                ids.add(str(sid))
    return ids


def truncate_to_last_newline(output_path: Path) -> int:
    """Truncate JSONL file at the last complete line.

    A crash mid-write can leave a partial line, which on resume gets re-processed,
    yielding duplicate sample_ids in the output. We scan back from EOF, find the
    last '\\n' byte, and truncate. Returns number of bytes truncated (0 if clean).
    """
    if not output_path.exists():
        return 0
    with output_path.open("rb+") as f:
        f.seek(0, 2)
        size = f.tell()
        if size == 0:
            return 0
        block = 4096
        pos = max(0, size - block)
        f.seek(pos)
        tail = f.read()
        last_nl = tail.rfind(b"\n")
        if last_nl < 0:
            f.truncate(0)
            return size
        new_size = pos + last_nl + 1
        if new_size < size:
            f.truncate(new_size)
            return size - new_size
    return 0


def build_backend(model: str, device: str, asr_cfg: dict | None = None):
    asr_cfg = asr_cfg or {}
    if model == "whisper":
        from src.keyword_biasing.inference.asr_backends.whisper_backend import (
            WhisperBackend,
        )

        w_cfg = dict(asr_cfg.get("whisper", {}))
        kwargs: dict[str, Any] = {"device": device}
        if "model_size" in w_cfg:
            kwargs["model_id"] = w_cfg["model_size"]
        if "compute_type" in w_cfg:
            kwargs["compute_type"] = w_cfg["compute_type"]
        if "beam_size" in w_cfg:
            kwargs["beam_size"] = int(w_cfg["beam_size"])
        if "language" in w_cfg:
            kwargs["language"] = w_cfg["language"]
        if "temperature" in w_cfg:
            kwargs["temperature"] = float(w_cfg["temperature"])
        if "no_speech_threshold" in w_cfg:
            kwargs["no_speech_threshold"] = float(w_cfg["no_speech_threshold"])
        if "condition_on_previous_text" in w_cfg:
            v = w_cfg["condition_on_previous_text"]
            if isinstance(v, str):
                kwargs["condition_on_previous_text"] = v.strip().lower() not in (
                    "false",
                    "0",
                    "no",
                    "",
                )
            else:
                kwargs["condition_on_previous_text"] = bool(v)
        if "enable_long_form_chunking" in w_cfg:
            v = w_cfg["enable_long_form_chunking"]
            if isinstance(v, str):
                kwargs["enable_long_form_chunking"] = v.strip().lower() not in (
                    "false",
                    "0",
                    "no",
                    "",
                )
            else:
                kwargs["enable_long_form_chunking"] = bool(v)
        if "chunk_length_s" in w_cfg:
            kwargs["chunk_length_s"] = float(w_cfg["chunk_length_s"])
        if "chunk_overlap_s" in w_cfg:
            kwargs["chunk_overlap_s"] = float(w_cfg["chunk_overlap_s"])
        return WhisperBackend(**kwargs)
    raise ValueError(f"unknown model: {model!r}")


def _select_glclap_keyword_subset(
    keywords: list[dict],
    subset_size: int,
) -> tuple[list[str], list[str]]:
    """Pick top-N keywords by score; return parallel (lemmas, surface_forms)."""
    if subset_size > 0:
        chosen = keywords[:subset_size]
    else:
        chosen = list(keywords)
    lemmas = [kw["lemma"] for kw in chosen]
    surfaces = [kw.get("surface_top", kw["lemma"]) for kw in chosen]
    return lemmas, surfaces


def build_glclap_context(
    *,
    keywords: list[dict],
    glclap_cfg: dict,
    device: str,
) -> GLCLAPContext:
    import torch

    from src.glclap.models.glclap import build_glclap_model

    checkpoint_path = glclap_cfg.get("checkpoint_path")
    if not checkpoint_path:
        raise ValueError(
            "glclap.checkpoint_path missing from config: set it to the GLCLAP best.pt path."
        )
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"GLCLAP checkpoint not found: {checkpoint_file}")

    mode = str(glclap_cfg.get("mode", "top_k"))
    top_k = glclap_cfg.get("top_k")
    threshold = glclap_cfg.get("threshold")
    if mode == "top_k":
        if top_k is None:
            raise ValueError("glclap.mode='top_k' requires glclap.top_k in config.")
        threshold = None
    elif mode == "threshold":
        if threshold is None:
            raise ValueError("glclap.mode='threshold' requires glclap.threshold in config.")
        top_k = None
    else:
        raise ValueError(f"glclap.mode must be 'top_k' or 'threshold', got {mode!r}.")

    subset_size = int(glclap_cfg.get("keyword_subset_size", 1000))
    sample_rate = int(glclap_cfg.get("sample_rate", 16000))
    text_max_length = int(glclap_cfg.get("text_max_length", 32))
    embedding_batch_size = int(glclap_cfg.get("embedding_batch_size", 256))
    cache_path = glclap_cfg.get("embedding_cache_path")

    _, surface_forms = _select_glclap_keyword_subset(keywords, subset_size)

    payload = torch.load(checkpoint_file, map_location=device, weights_only=False)
    saved_config = payload.get("config")
    if not saved_config:
        raise ValueError(
            f"GLCLAP checkpoint {checkpoint_file} has no embedded 'config'; "
            "cannot rebuild model architecture."
        )
    saved_config = dict(saved_config)
    saved_config.setdefault("model", {})["local_files_only"] = True

    model = build_glclap_model(saved_config)
    if "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"])
    elif "projection_heads_state_dict" in payload:
        model.projection_heads.load_state_dict(payload["projection_heads_state_dict"])
    else:
        raise KeyError(
            f"GLCLAP checkpoint {checkpoint_file} has neither model_state_dict nor "
            "projection_heads_state_dict."
        )
    model = model.to(device)
    model.eval()

    embeddings = _load_or_compute_embeddings(
        surface_forms=surface_forms,
        model=model,
        text_max_length=text_max_length,
        embedding_batch_size=embedding_batch_size,
        device=device,
        cache_path=cache_path,
    )

    return GLCLAPContext(
        model=model,
        keyword_surface_forms=surface_forms,
        keyword_embeddings=embeddings,
        mode=mode,
        top_k=int(top_k) if top_k is not None else None,
        threshold=float(threshold) if threshold is not None else None,
        sample_rate=sample_rate,
        device=device,
    )


def _load_or_compute_embeddings(
    *,
    surface_forms: list[str],
    model: Any,
    text_max_length: int,
    embedding_batch_size: int,
    device: str,
    cache_path: str | None,
) -> Any:
    import torch

    if cache_path:
        cache_file = Path(cache_path)
        if cache_file.exists():
            cached = torch.load(cache_file, map_location="cpu", weights_only=False)
            cached_surfaces = cached.get("surface_forms")
            cached_emb = cached.get("embeddings")
            if cached_surfaces == surface_forms and cached_emb is not None:
                print(f"Loaded {cached_emb.shape[0]} keyword embeddings from cache: {cache_file}")
                return cached_emb
            print(
                f"Keyword cache mismatch ({cache_file}); recomputing embeddings "
                "(cached surfaces differ from current subset)."
            )

    from transformers import BertTokenizer

    from src.keyword_biasing.inference.retrieval import compute_keyword_embeddings

    tokenizer = BertTokenizer.from_pretrained(
        model.text_encoder.model_name,
        local_files_only=True,
    )
    embeddings = compute_keyword_embeddings(
        surface_forms,
        model,
        tokenizer,
        device=device,
        batch_size=embedding_batch_size,
        max_length=text_max_length,
    )

    if cache_path:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"surface_forms": surface_forms, "embeddings": embeddings},
            cache_file,
        )
        print(f"Saved {embeddings.shape[0]} keyword embeddings to cache: {cache_file}")

    return embeddings


def run(
    *,
    samples: Iterable[dict],
    backend: Any,
    model: str,
    prompt_config: str,
    lemma_surface: dict[str, str],
    random_k: int,
    global_seed: int,
    output_path: Path,
    num_samples: int,
    processed_ids: set[str],
    skip_first: int = 0,
    glclap_context: GLCLAPContext | None = None,
    filter_hallucinations: bool = True,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_skipped = 0
    model_tag = MODEL_TAGS[model]
    asr_model_id = getattr(backend, "model_id", None) or model_tag

    with output_path.open("a", encoding="utf-8") as handle:
        for n_seen, sample in enumerate(samples):
            # Contiguous-range sharding: process iteration positions
            # [skip_first, skip_first+num_samples). Break by POSITION (n_seen), not
            # n_written, so resume (processed_ids skips) can't overrun the range.
            if n_seen < skip_first:
                continue
            if num_samples >= 0 and (n_seen - skip_first) >= num_samples:
                break
            sid = sample["sample_id"]
            if sid in processed_ids:
                n_skipped += 1
                continue

            audio_array, sr = decode_audio_bytes(sample["audio_bytes"])
            duration_s = float(len(audio_array)) / float(sr)

            prompt_keywords = build_prompt_keywords(
                prompt_config,
                lemma_surface=lemma_surface,
                sample_id=sid,
                transcript=sample["ref"],
                random_k=random_k,
                global_seed=global_seed,
                audio_array=audio_array,
                glclap_context=glclap_context,
            )
            prompt_value = format_prompt_for_backend(model, prompt_keywords)

            result = backend.transcribe(
                audio_array,
                sample_rate=sr,
                prompt=prompt_value,
            )

            hyp = result.get("hyp", "")
            hallucination_filtered = False
            if model == "whisper" and filter_hallucinations and _is_whisper_hallucination(hyp):
                hyp = ""
                hallucination_filtered = True

            line = {
                "sample_id": sid,
                "duration_s": duration_s,
                "speaker_id": sample["speaker_id"],
                "ref": sample["ref"],
                "hyp": hyp,
                "model": model_tag,
                "asr_model_id": asr_model_id,
                "config": prompt_config,
                "prompt_keywords": prompt_keywords,
                "n_prompt_keywords": len(prompt_keywords),
                "asr_temperature": 0.0,
                "wall_time_s": result["wall_time_s"],
            }
            if model == "whisper":
                line["no_speech_prob"] = float(result.get("no_speech_prob", 0.0))
                line["hallucination_filtered"] = hallucination_filtered

            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
            handle.flush()
            n_written += 1

    print(f"wrote {n_written} new lines, skipped {n_skipped} already-processed")
    return n_written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ASR over an utterance-level dataset (TED-LIUM or Earnings-22)."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=list(MODEL_TAGS.keys()))
    parser.add_argument("--prompt-config", required=True, choices=list(PROMPT_CONFIGS))
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CHOICES),
        default="tedlium",
        help="Source dataset. tedlium uses --tedlium-dir; earnings22 uses HF.",
    )
    parser.add_argument(
        "--tedlium-dir",
        type=Path,
        default=None,
        help="Required when --dataset=tedlium.",
    )
    parser.add_argument(
        "--earnings22-hf-path",
        default="distil-whisper/earnings22",
        help="HF dataset path for Earnings-22 (parquet mirror, no loading script).",
    )
    parser.add_argument(
        "--earnings22-split",
        default="test",
        help="HF split for Earnings-22 (only `test` exists on the mirror).",
    )
    parser.add_argument(
        "--earnings22-config",
        default="chunked",
        help="HF config: `chunked` (57k short ~7-20s segments, default) or `full` (125 1h files). Chunked is correct for prompt biasing eval (full has 30s prompt window dilution).",
    )
    parser.add_argument(
        "--earnings22-cache-dir",
        default=None,
        help="Override HF datasets cache dir (defaults to HF_DATASETS_CACHE / TMPDIR).",
    )
    parser.add_argument(
        "--earnings22-parquet-dir",
        default=None,
        help="Local directory containing pre-downloaded parquet shards from snapshot_download(revision='refs/convert/parquet'). When set, bypasses datasets.load_dataset (which has a dill fingerprinting bug on the chunked config). Layout expected: <dir>/<config>/<split>/*.parquet.",
    )
    parser.add_argument("--keywords", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=-1)
    parser.add_argument(
        "--skip-first",
        type=int,
        default=0,
        help="skip the first K dataset positions (contiguous-range sharding); combine with --num-samples for [K, K+N)",
    )
    parser.add_argument("--random-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cfg = load_config(args.config) if args.config.exists() else {}
    random_k = (
        args.random_k
        if args.random_k is not None
        else int(cfg.get("random_k", cfg.get("random_K", cfg.get("K", 20))))
    )

    keywords = load_keywords(args.keywords)
    surface_map = lemma_to_surface(keywords)
    truncated = truncate_to_last_newline(args.output)
    if truncated:
        print(f"resume: truncated {truncated} bytes of partial JSONL at end of {args.output}")
    processed = collect_processed_ids(args.output)

    glclap_context: GLCLAPContext | None = None
    if args.prompt_config == "glclap":
        glclap_cfg = cfg.get("glclap")
        if not glclap_cfg:
            raise ValueError("prompt-config=glclap requires a 'glclap' section in the YAML config.")
        glclap_context = build_glclap_context(
            keywords=keywords,
            glclap_cfg=glclap_cfg,
            device=args.device,
        )

    backend = build_backend(args.model, args.device, asr_cfg=cfg.get("asr"))

    dataset_cfg = cfg.get("dataset", {}) or {}
    dataset_name = args.dataset
    # Allow YAML to override the default if user didn't pass --dataset.
    if dataset_name == "tedlium" and dataset_cfg.get("name") in DATASET_CHOICES:
        dataset_name = dataset_cfg["name"]

    if dataset_name == "tedlium" and args.tedlium_dir is None:
        raise ValueError("--dataset tedlium requires --tedlium-dir.")

    samples = iter_dataset_samples(
        dataset=dataset_name,
        tedlium_dir=args.tedlium_dir,
        earnings22_hf_path=args.earnings22_hf_path
        or dataset_cfg.get("hf_path", "distil-whisper/earnings22"),
        earnings22_split=args.earnings22_split or dataset_cfg.get("split", "test"),
        earnings22_config=args.earnings22_config or dataset_cfg.get("config", "chunked"),
        earnings22_cache_dir=args.earnings22_cache_dir,
        earnings22_parquet_dir=args.earnings22_parquet_dir or dataset_cfg.get("parquet_dir"),
    )

    run(
        samples=samples,
        backend=backend,
        model=args.model,
        prompt_config=args.prompt_config,
        lemma_surface=surface_map,
        random_k=random_k,
        global_seed=args.seed,
        output_path=args.output,
        num_samples=args.num_samples,
        processed_ids=processed,
        skip_first=args.skip_first,
        glclap_context=glclap_context,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
