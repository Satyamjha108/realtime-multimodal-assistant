"""Speech-to-Text (faster-whisper tiny.en/base.en with offline CI fallback)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    latency_ms: float
    backend: str


class WhisperSTT:
    """Transcribes PCM16 audio chunks via faster-whisper or lightweight fallback."""

    def __init__(self, model_size: str = "tiny.en", prefer_whisper: bool = True) -> None:
        self.model_size = model_size
        self._model = self._load_model() if prefer_whisper else None

    def _load_model(self) -> object | None:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            return WhisperModel(self.model_size, device="cpu", compute_type="int8")
        except (ImportError, OSError, RuntimeError):
            return None

    @property
    def backend(self) -> str:
        return f"faster-whisper:{self.model_size}" if self._model is not None else "pcm-energy-fallback"

    def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> TranscriptResult:
        t0 = time.perf_counter()
        if self._model is not None and pcm_bytes:
            audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            segments, _ = self._model.transcribe(audio, language="en")  # type: ignore[attr-defined]
            text = " ".join(seg.text.strip() for seg in segments).strip()
        else:
            duration_s = len(pcm_bytes) / (2 * sample_rate) if pcm_bytes else 0.0
            text = f"[speech segment {duration_s:.2f}s]" if duration_s > 0 else ""

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return TranscriptResult(text=text, latency_ms=latency_ms, backend=self.backend)
