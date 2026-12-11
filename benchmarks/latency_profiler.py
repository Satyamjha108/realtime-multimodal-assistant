"""Latency & Peak RAM Profiler for Real-Time Multimodal Assistant."""

from __future__ import annotations

import asyncio
import json
import resource
import time
from pathlib import Path

import numpy as np

from src.frame_sampler import SmartFrameSampler
from src.orchestrator import MultimodalOrchestrator
from src.stt import WhisperSTT
from src.vad import EnergyVAD


async def run_profiler() -> dict[str, object]:
    vad = EnergyVAD()
    stt = WhisperSTT(prefer_whisper=False)
    sampler = SmartFrameSampler()
    orch = MultimodalOrchestrator(vad=vad, stt=stt, sampler=sampler)

    pcm = (np.ones(1600, dtype=np.int16) * 5000).tobytes()
    t0 = time.perf_counter()
    _ = vad.process_pcm16(pcm)
    _ = stt.transcribe_pcm16(pcm)
    vad_to_stt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    frame = np.full((120, 160), 140, dtype=np.uint8)
    t1 = time.perf_counter()
    _ = sampler.consider(frame)
    frame_sample_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    ttft_ms = 0.0
    t2 = time.perf_counter()

    def on_tok(_tok: str) -> None:
        nonlocal ttft_ms
        if ttft_ms == 0.0:
            ttft_ms = round((time.perf_counter() - t2) * 1000.0, 3)

    task = asyncio.create_task(orch.stream_response("Describe desk", on_token=on_tok, token_delay_sec=0.02))
    await asyncio.sleep(0.015)
    barge_in_ms = await orch.cancel_active_response()
    await task

    # Peak RSS on macOS is returned in bytes
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_ram_mb = round(rss_bytes / (1024 * 1024), 2)

    metrics = {
        "vad_to_stt_ms": vad_to_stt_ms,
        "frame_sample_ms": frame_sample_ms,
        "vlm_ttft_ms": ttft_ms,
        "barge_in_cancel_ms": barge_in_ms,
        "peak_ram_mb": peak_ram_mb,
    }
    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_profiler()), indent=2))
