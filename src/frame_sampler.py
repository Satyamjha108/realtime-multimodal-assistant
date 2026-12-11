"""Smart 1 FPS frame sampler that discards static duplicate frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SampledFrame:
    accepted: bool
    change_score: float
    frame: np.ndarray | None


class SmartFrameSampler:
    """Compares normalized frame histograms / pixel deltas to skip redundant keyframes."""

    def __init__(self, diff_threshold: float = 0.05) -> None:
        self.diff_threshold = diff_threshold
        self._last_hist: np.ndarray | None = None
        self._latest_frame: np.ndarray | None = None

    def _histogram(self, frame: np.ndarray) -> np.ndarray:
        hist, _ = np.histogram(frame.ravel(), bins=16, range=(0, 256))
        total = float(hist.sum()) or 1.0
        return hist.astype(np.float32) / total

    def consider(self, frame: np.ndarray, force_visual_query: bool = False) -> SampledFrame:
        hist = self._histogram(frame)
        if self._last_hist is None:
            self._last_hist = hist
            self._latest_frame = frame
            return SampledFrame(accepted=True, change_score=1.0, frame=frame)

        l1_diff = float(np.sum(np.abs(hist - self._last_hist))) / 2.0
        if force_visual_query or l1_diff >= self.diff_threshold:
            self._last_hist = hist
            self._latest_frame = frame
            return SampledFrame(accepted=True, change_score=round(l1_diff, 4), frame=frame)

        return SampledFrame(accepted=False, change_score=round(l1_diff, 4), frame=None)

    @property
    def latest_keyframe(self) -> np.ndarray | None:
        return self._latest_frame
