"""Common ASR backend interface for keyword-biasing experiments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class ASRBackend(ABC):
    @abstractmethod
    def transcribe(
        self,
        audio: str | np.ndarray,
        *,
        sample_rate: int = 16000,
        prompt: str | list[str] | None = None,
    ) -> dict:
        """Transcribe one utterance.

        `audio` is either a file path (str) or a 1-D float32 waveform (np.ndarray)
        at `sample_rate` Hz (default 16k). Returns at least {hyp, wall_time_s}.
        """
