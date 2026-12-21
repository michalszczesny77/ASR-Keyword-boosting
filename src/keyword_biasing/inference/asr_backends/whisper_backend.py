"""Whisper-large-v3 backend via faster-whisper (CTranslate2 fp16).

Uses `initial_prompt: str` to inject keywords. Hard limit of 224 BPE tokens
enforced by the underlying tokenizer; see `prompt_builder.build_whisper_prompt`.

Long-form chunking: faster-whisper's `initial_prompt` only conditions the FIRST
30s window per audio. For long-form audio (e.g. Earnings-22 full = 1h files)
this dilutes keyword influence ~100x. When `enable_long_form_chunking=True` we
split the waveform into `chunk_length_s`-second windows with a small overlap,
re-issue the SAME initial_prompt for each window, and concatenate hyps.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.keyword_biasing.inference.asr_backends.base import ASRBackend

if TYPE_CHECKING:
    import numpy as np


class WhisperBackend(ASRBackend):
    def __init__(
        self,
        model_id: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 5,
        language: str = "en",
        temperature: float = 0.0,
        no_speech_threshold: float = 0.6,
        compression_ratio_threshold: float = 2.4,
        log_prob_threshold: float = -1.0,
        condition_on_previous_text: bool = False,
        enable_long_form_chunking: bool = True,
        chunk_length_s: float = 30.0,
        chunk_overlap_s: float = 1.0,
    ) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model_id, device=device, compute_type=compute_type)
        self._beam_size = beam_size
        self._language = language
        # Temperature fallback: faster-whisper retries higher temperatures when a
        # decode trips the compression-ratio / log-prob thresholds. This is the
        # standard anti-hallucination guard that breaks keyword-repetition loops
        # (e.g. "liabilities separation" x N) that temperature=0 alone falls into.
        if isinstance(temperature, (int, float)) and float(temperature) == 0.0:
            self._temperatures: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        elif isinstance(temperature, (int, float)):
            self._temperatures = (float(temperature),)
        else:
            self._temperatures = tuple(temperature)
        self._no_speech_threshold = no_speech_threshold
        self._compression_ratio_threshold = compression_ratio_threshold
        self._log_prob_threshold = log_prob_threshold
        self._condition_on_previous_text = condition_on_previous_text
        self._enable_long_form_chunking = bool(enable_long_form_chunking)
        self._chunk_length_s = float(chunk_length_s)
        self._chunk_overlap_s = float(chunk_overlap_s)
        self.model_id = model_id

    def _transcribe_once(
        self,
        audio: str | np.ndarray,
        initial_prompt: str | None,
    ) -> tuple[str, float, str, float]:
        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            audio,
            language=self._language,
            beam_size=self._beam_size,
            temperature=self._temperatures,
            initial_prompt=initial_prompt,
            no_speech_threshold=self._no_speech_threshold,
            compression_ratio_threshold=self._compression_ratio_threshold,
            log_prob_threshold=self._log_prob_threshold,
            condition_on_previous_text=self._condition_on_previous_text,
        )
        segs = list(segments)
        wall_time_s = time.perf_counter() - t0

        hyp = " ".join(s.text.strip() for s in segs).strip()
        no_speech_probs = [getattr(s, "no_speech_prob", 0.0) for s in segs]
        avg_no_speech = (
            float(sum(no_speech_probs) / len(no_speech_probs)) if no_speech_probs else 0.0
        )
        language = getattr(info, "language", self._language)
        return hyp, float(wall_time_s), language, avg_no_speech

    def transcribe(
        self,
        audio: str | np.ndarray,
        *,
        sample_rate: int = 16000,
        prompt: str | list[str] | None = None,
    ) -> dict:
        initial_prompt = " ".join(prompt) if isinstance(prompt, list) else prompt

        use_chunking = self._enable_long_form_chunking and self._is_long_ndarray(audio, sample_rate)

        if not use_chunking:
            hyp, wall_time_s, language, avg_no_speech = self._transcribe_once(audio, initial_prompt)
            return {
                "hyp": hyp,
                "wall_time_s": wall_time_s,
                "language": language,
                "no_speech_prob": avg_no_speech,
            }

        chunks = self._split_audio(audio, sample_rate)
        hyps: list[str] = []
        total_wall = 0.0
        no_speech_probs: list[float] = []
        language = self._language
        for chunk in chunks:
            h, w, lang, nsp = self._transcribe_once(chunk, initial_prompt)
            if h:
                hyps.append(h)
            total_wall += w
            no_speech_probs.append(nsp)
            language = lang

        hyp = " ".join(hyps).strip()
        avg_no_speech = (
            float(sum(no_speech_probs) / len(no_speech_probs)) if no_speech_probs else 0.0
        )
        return {
            "hyp": hyp,
            "wall_time_s": float(total_wall),
            "language": language,
            "no_speech_prob": avg_no_speech,
        }

    def _is_long_ndarray(self, audio: str | np.ndarray, sample_rate: int) -> bool:
        """Chunk only ndarrays longer than 2 * chunk_length_s. File paths skip chunking."""
        if isinstance(audio, str):
            return False
        try:
            length = len(audio)
        except TypeError:
            return False
        duration_s = float(length) / float(sample_rate)
        return duration_s >= 2.0 * self._chunk_length_s

    def _split_audio(self, audio: np.ndarray, sample_rate: int) -> list:
        """Split ndarray into chunk_length_s windows with chunk_overlap_s overlap."""
        chunk_samples = int(self._chunk_length_s * sample_rate)
        overlap_samples = int(self._chunk_overlap_s * sample_rate)
        step = max(1, chunk_samples - overlap_samples)
        total = len(audio)
        chunks = []
        start = 0
        while start < total:
            end = min(start + chunk_samples, total)
            chunks.append(audio[start:end])
            if end >= total:
                break
            start += step
        return chunks
