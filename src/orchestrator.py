"""Asyncio Barge-In Interruption Engine & Multimodal Orchestrator."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable

from src.frame_sampler import SmartFrameSampler
from src.stt import WhisperSTT
from src.vad import EnergyVAD


class MultimodalOrchestrator:
    """Coordinates VAD, STT, frame sampling, LLM/VLM streaming, and <100ms barge-in."""

    def __init__(
        self,
        vad: EnergyVAD | None = None,
        stt: WhisperSTT | None = None,
        sampler: SmartFrameSampler | None = None,
    ) -> None:
        self.vad = vad or EnergyVAD()
        self.stt = stt or WhisperSTT(prefer_whisper=False)
        self.sampler = sampler or SmartFrameSampler()
        self._active_task: asyncio.Task[None] | None = None
        self.last_barge_in_ms: float = 0.0

    async def cancel_active_response(self) -> float:
        """Immediately cancel any in-flight LLM/TTS response task and return latency in ms."""
        t0 = time.perf_counter()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._active_task
        self._active_task = None
        self.last_barge_in_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self.last_barge_in_ms

    async def stream_response(
        self,
        prompt: str,
        on_token: Callable[[str], None],
        token_delay_sec: float = 0.01,
    ) -> None:
        """Stream response tokens until completed or cancelled by barge-in."""
        has_frame = self.sampler.latest_keyframe is not None
        words = (
            f"Acknowledged '{prompt}' with visual context={has_frame}. "
            "Streaming low-latency local response tokens."
        ).split()

        async def _runner() -> None:
            for w in words:
                on_token(w + " ")
                await asyncio.sleep(token_delay_sec)

        await self.cancel_active_response()
        self._active_task = asyncio.create_task(_runner())
        with contextlib.suppress(asyncio.CancelledError):
            await self._active_task

    async def fake_token_generator(self, prompt: str) -> AsyncIterator[str]:
        for word in f"Assistant response to: {prompt}".split():
            yield word + " "
            await asyncio.sleep(0.005)
