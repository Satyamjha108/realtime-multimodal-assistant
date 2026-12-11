"""Energy-based Voice Activity Detection (VAD) for PCM16 audio frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VadDecision:
    is_speech: bool
    rms_energy: float
    speech_started: bool
    speech_ended: bool


class EnergyVAD:
    """Detects speech start/stop with hangover smoothing."""

    def __init__(self, energy_threshold: float = 0.02, hangover_frames: int = 4) -> None:
        self.energy_threshold = energy_threshold
        self.hangover_frames = hangover_frames
        self._in_speech = False
        self._silence_count = 0

    def process_pcm16(self, pcm_bytes: bytes) -> VadDecision:
        if not pcm_bytes:
            return VadDecision(False, 0.0, False, False)

        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
        active = rms >= self.energy_threshold

        started = False
        ended = False
        if active:
            self._silence_count = 0
            if not self._in_speech:
                self._in_speech = True
                started = True
        elif self._in_speech:
            self._silence_count += 1
            if self._silence_count >= self.hangover_frames:
                self._in_speech = False
                self._silence_count = 0
                ended = True

        return VadDecision(
            is_speech=self._in_speech,
            rms_energy=round(rms, 5),
            speech_started=started,
            speech_ended=ended,
        )
